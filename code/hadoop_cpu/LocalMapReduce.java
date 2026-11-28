import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.Comparator;
import java.util.List;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.atomic.AtomicLong;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.TaskCounter;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.input.NLineInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.util.VersionInfo;

/** Submit Hadoop jobs on the benchmark host and keep the JVM available between fits. */
public final class LocalMapReduce {
    private enum Input { FEATURE_BYTES, ROWS }
    private static final boolean PROFILE_TRAINING = Boolean.getBoolean("mio.profile.training");
    private static final ConcurrentLinkedQueue<long[]> mapSpans = new ConcurrentLinkedQueue<>();
    private static final AtomicLong reduceNs = new AtomicLong();

    // LocalJobRunner executes consecutive jobs in this JVM. Measure overlap within each job.
    private static long[] mapActiveNs() {
        var events = new ArrayList<long[]>();
        for (long[] span : mapSpans) {
            events.add(new long[]{span[0], 1});
            events.add(new long[]{span[1], -1});
        }
        events.sort(Comparator.comparingLong(event -> event[0]));
        long[] elapsed = new long[2];
        int active = 0;
        long previous = 0;
        for (long[] event : events) {
            if (active > 0) elapsed[Math.min(active, 2) - 1] += event[0] - previous;
            active += (int) event[1];
            previous = event[0];
        }
        return elapsed;
    }

    public static final class WorkMapper extends Mapper<LongWritable, Text, Text, Text> {
        private double[] beta;

        @Override
        protected void setup(Context context) throws IOException {
            Configuration conf = context.getConfiguration();
            if (conf.get("mio.operation").equals("logistic")) {
                beta = decode(Files.readString(java.nio.file.Path.of(conf.get("mio.beta"))).trim());
            }
        }

        @Override
        protected void map(LongWritable offset, Text value, Context context)
                throws IOException, InterruptedException {
            Configuration conf = context.getConfiguration();
            String[] fields = value.toString().split("\t");
            if (beta != null) {
                int first = Integer.parseInt(fields[1]);
                int stop = Integer.parseInt(fields[2]);
                long rowBytes = (beta.length + 1L) * Double.BYTES;
                long size = (stop - first) * rowBytes;
                double[] sums = new double[beta.length + 1];
                long started = PROFILE_TRAINING ? System.nanoTime() : 0;
                try (FileChannel file = FileChannel.open(java.nio.file.Path.of(conf.get("mio.source")),
                                                         StandardOpenOption.READ)) {
                    DoubleBuffer block = file.map(FileChannel.MapMode.READ_ONLY, first * rowBytes, size)
                                             .order(ByteOrder.LITTLE_ENDIAN).asDoubleBuffer();
                    accumulate(block, stop - first, beta, sums);
                }
                if (PROFILE_TRAINING) mapSpans.add(new long[]{started, System.nanoTime()});
                context.getCounter(Input.FEATURE_BYTES).increment(size);
                context.getCounter(Input.ROWS).increment(stop - first);
                context.write(new Text("gradient"), new Text(encode(sums)));
                return;
            }

            List<String> command = new ArrayList<>(List.of(conf.get("mio.python"), conf.get("mio.worker"),
                    conf.get("mio.operation"), conf.get("mio.source"), conf.get("mio.models")));
            command.addAll(Arrays.asList(fields));
            boolean profileForest = PROFILE_TRAINING && conf.get("mio.operation").equals("forest");
            ProcessBuilder worker = new ProcessBuilder(command).redirectError(ProcessBuilder.Redirect.INHERIT);
            var trace = new StringBuilder();
            if (profileForest) worker.environment().put("MIO_FOREST_TRACE", "1");
            long started = profileForest ? System.nanoTime() : 0;
            Process child = worker.start();
            String answer;
            try (BufferedReader response = child.inputReader(StandardCharsets.UTF_8)) {
                answer = response.readLine();
                while (profileForest && answer != null && answer.startsWith("PROFILE\t")) {
                    trace.append(answer.substring("PROFILE\t".length())).append('\t')
                            .append(System.nanoTime()).append('\n');
                    answer = response.readLine();
                }
                if (response.readLine() != null || child.waitFor() != 0 || answer == null) {
                    throw new IOException("Python worker failed for map record " + value);
                }
            } finally {
                if (child.isAlive()) child.destroyForcibly();
            }
            if (profileForest) {
                long finished = System.nanoTime();
                mapSpans.add(new long[]{started, finished});
                trace.insert(0, "process\t" + started + "\t" + finished + "\n");
                Files.writeString(java.nio.file.Path.of(conf.get("mio.models"), "tree-" + fields[0] + ".trace"),
                                  trace);
            }
            String[] pair = answer.split("\t", 2);
            if (pair.length != 2 || !pair[0].equals(fields[0])) {
                throw new IOException("Unexpected worker output for map record " + value);
            }
            context.write(new Text(pair[0]), new Text(pair[1]));
        }
    }

    private static void accumulate(DoubleBuffer rows, int count, double[] beta, double[] sums) {
        int features = beta.length - 1;
        int width = beta.length + 1;
        for (int row = 0; row < count; row++) {
            int start = row * width;
            double y = rows.get(start);
            double weight = rows.get(start + 1);
            int x = start + 2;
            double score = beta[features];
            for (int j = 0; j < features; j++) score += rows.get(x + j) * beta[j];
            double exp = Math.exp(-Math.abs(score));
            double p = score >= 0 ? 1 / (1 + exp) : exp / (1 + exp);
            double residual = weight * (p - y);
            for (int j = 0; j < features; j++) sums[j] += residual * rows.get(x + j);
            sums[features] += residual;
            double penalty = score >= 0 ? (1 - y) * score : -y * score;
            sums[beta.length] += weight * (Math.log1p(exp) + penalty);
        }
    }

    public static final class SumReducer extends Reducer<Text, Text, Text, Text> {
        @Override
        protected void reduce(Text key, Iterable<Text> values, Context context)
                throws IOException, InterruptedException {
            long started = PROFILE_TRAINING ? System.nanoTime() : 0;
            double[] sum = null;
            for (Text value : values) {
                double[] terms = decode(value.toString());
                if (sum == null) sum = new double[terms.length];
                if (sum.length != terms.length) throw new IOException("Gradient lengths differ");
                for (int i = 0; i < sum.length; i++) sum[i] += terms[i];
            }
            context.write(key, new Text(encode(sum)));
            if (PROFILE_TRAINING) reduceNs.addAndGet(System.nanoTime() - started);
        }
    }

    private static String encode(double[] values) {
        ByteBuffer buffer = ByteBuffer.allocate(values.length * Double.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        buffer.asDoubleBuffer().put(values);
        return Base64.getEncoder().encodeToString(buffer.array());
    }

    private static double[] decode(String value) {
        DoubleBuffer buffer = ByteBuffer.wrap(Base64.getDecoder().decode(value))
                                        .order(ByteOrder.LITTLE_ENDIAN).asDoubleBuffer();
        double[] values = new double[buffer.remaining()];
        buffer.get(values);
        return values;
    }

    private static void submit(Configuration base, String[] request) throws Exception {
        String operation = request[0];
        boolean profile = PROFILE_TRAINING && (operation.equals("logistic") || operation.equals("forest"));
        long started = profile ? System.nanoTime() : 0;
        if (profile) {
            mapSpans.clear();
            reduceNs.set(0);
        }
        Configuration config = new Configuration(base);
        config.set("mio.operation", operation);
        config.set("mio.source", request[2]);
        config.set("mio.models", request[4]);
        config.set("mio.beta", request[5]);
        Job job = Job.getInstance(config, "Vehicle classification " + operation);
        job.setJarByClass(LocalMapReduce.class);
        job.setInputFormatClass(NLineInputFormat.class);
        NLineInputFormat.setNumLinesPerSplit(job, 1);
        job.setMapperClass(WorkMapper.class);
        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(Text.class);
        job.setNumReduceTasks(operation.equals("logistic") ? 1 : 0);
        if (operation.equals("logistic")) job.setReducerClass(SumReducer.class);
        FileInputFormat.setInputPaths(job, new Path(java.nio.file.Path.of(request[1]).toUri()));
        FileOutputFormat.setOutputPath(job, new Path(java.nio.file.Path.of(request[3]).toUri()));
        if (!job.waitForCompletion(false)) throw new IOException("Hadoop job failed: " + job.getStatus());
        var counters = job.getCounters();
        System.out.printf("DONE\t%d\t%d\t%d\t%d\t%d",
                counters.findCounter(TaskCounter.MAP_INPUT_RECORDS).getValue(),
                counters.findCounter(TaskCounter.REDUCE_INPUT_RECORDS).getValue(),
                counters.findCounter(TaskCounter.MAP_OUTPUT_BYTES).getValue(),
                counters.findCounter(Input.ROWS).getValue(),
                counters.findCounter(Input.FEATURE_BYTES).getValue());
        if (profile) {
            long jobNs = System.nanoTime() - started;
            long[] maps = mapActiveNs();
            System.out.printf("\t%d\t%d\t%d\t%d\t%d",
                    jobNs, maps[0] + maps[1], reduceNs.get(), maps[0], maps[1]);
        }
        System.out.println();
    }

    public static void main(String[] args) throws Exception {
        Configuration conf = new Configuration();
        conf.set("fs.defaultFS", "file:///");
        conf.set("mapreduce.framework.name", "local");
        conf.set("mapreduce.jobtracker.address", "local");
        conf.set("mapreduce.cluster.local.dir", java.nio.file.Path.of(args[1], "local").toString());
        conf.set("hadoop.tmp.dir", java.nio.file.Path.of(args[1], "tmp").toString());
        conf.set("mapreduce.jobtracker.staging.root.dir",
                 java.nio.file.Path.of(args[1], "staging").toUri().toString());
        conf.setInt("mapreduce.local.map.tasks.maximum", Integer.parseInt(args[0]));
        conf.setInt("mapreduce.local.reduce.tasks.maximum", 1);
        conf.setInt("mapreduce.client.completion.pollinterval", 25);
        conf.setInt("mapreduce.task.io.sort.mb", 8);
        conf.setBoolean("mapreduce.map.speculative", false);
        conf.set("mio.python", args[2]);
        conf.set("mio.worker", args[3]);
        System.out.println("READY\t" + VersionInfo.getVersion());
        try (BufferedReader input = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
            for (String line; (line = input.readLine()) != null;) {
                submit(conf, line.split("\t", -1));
            }
        }
    }
}
