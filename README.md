# CS4480 Data-Intensive Computing | Traffic Image Classification

This project classifies MIO-TCD images as vehicle or background. It uses 512,902 labeled images and 1,764 HOG features per image. The final report compares conventional CPU execution, Hadoop MapReduce, and Apache Spark at 1, 2, 4, and 8 cores on one Windows laptop with an AMD Ryzen AI 9 365 CPU.

## Get the data

Download the original classification archive and keep it as a single TAR file. The data script checks its SHA-256 and checks the labels against the public index. The supplied split manifest records the image IDs, source classes, pixel fingerprints, and split assignments. The data script checks that identical decoded images stay in one split. [MIO-TCD dataset and license](https://tcd.miovision.com/challenge/dataset.html) · [Classification archive](https://tcd.miovision.com/static/dataset/MIO-TCD-Classification.tar)

| Split | Images |
| --- | ---: |
| Train | 359,463 |
| Validation | 76,980 |
| Test | 76,459 |

## Reproduce model evaluation and figures (Sections 6.1 and 6.2)

The saved Spark evaluation used Linux, Python 3.11.5, Java 17, and Pillow with IJG JPEG 9e. Use the same JPEG decoder for exact pixel values. Set JAVA_HOME to the JDK. The Spark fit uses a 40 GiB driver heap. Use a run directory with room for the feature files and Spark work files.

~~~bash
conda create -n traffic-evaluation python=3.11.5 pillow=9.4.0 jpeg=9e
conda activate traffic-evaluation
python -m pip install -r requirements-server.txt

archive=/absolute/path/to/MIO-TCD-Classification.tar
run=run/evaluation
python code/course_data.py --root "$run" --archive "$archive"
python code/prepare_parallel_cpu.py --root "$run"
python code/spark_models.py --root "$run"
python code/analyze.py --root "$run"
python code/figures.py --root "$run" --archive "$archive"
~~~

The model script selects the Spark models by validation macro F1. The analysis computes the held-out test scores for Table 3. It uses a vehicle score above 0.50 for the logistic regression decisions. The figures script writes Figures 1 to 6. The source montage includes pedestrians for illustration. The training and test sets use vehicles and background.

## Reproduce the CPU scaling experiment (Section 6.3)

Use Python 3.12, Java 17, and the Windows requirements file. Set JAVA_HOME to the JDK. Set HADOOP_HOME to the directory with Hadoop 3.3.4 Windows tools, and put its bin directory on PATH. That directory supplies winutils.exe and hadoop.dll. PySpark supplies the Hadoop Java libraries.

Choose a drive with at least 30 GB free for the run files. Keep the scratch path free of spaces for the Windows Spark launcher. Use the same CPU IDs for all methods at each core count. The example IDs select one logical CPU per physical core on the report PC.

~~~powershell
python -m pip install -r requirements-windows.txt
$archive = 'D:\data\MIO-TCD-Classification.tar'
$run = 'D:\traffic-run'
$scratch = 'D:\traffic-scratch'
New-Item -ItemType Directory -Path $scratch -Force | Out-Null
$env:TEMP = $scratch
$env:TMP = $scratch

python code/course_data.py --root $run --archive $archive
python code/prepare_parallel_cpu.py --root $run --windows-training
$baseline = "$run/results/baseline"
$profiles = "$run/results/profile-training"
python code/benchmark_parallel_cpu.py --root $run --output $baseline --scratch $scratch --cpu-ids 0 2 4 6 8 10 12 14 --cores 1 2 4 8 --stages hog --resume
python code/benchmark_parallel_cpu.py --root $run --output $baseline --scratch $scratch --cpu-ids 0 2 4 6 8 10 12 14 --cores 1 2 4 8 --methods conventional --stages logistic forest --resume
foreach ($cores in (1, 2, 4, 8)) {
    $cell = Join-Path $profiles ("cores-{0:00}" -f $cores)
    python code/benchmark_parallel_cpu.py --root $run --output $cell --scratch $scratch --cpu-ids 0 2 4 6 8 10 12 14 --cores $cores --methods hadoop spark --stages logistic forest --repeats 1 --spark-memory 10g --profile-hadoop-training --spark-event-log "$cell/spark-events"
}
~~~

Table 4 uses the baseline runs for HOG and conventional training. It uses the runs with profiling for Hadoop and Spark training. Speedup is the one-core time divided by the eight-core time for the same workload and method. Each fit timer excludes input preparation and validation.

## Reproduce the 8-core timing breakdown (Section 7)

Table 5 uses the Hadoop counters and Spark events from eight-core training. The next command builds Tables 4 and 5 as Markdown and CSV. For the saved report runs, set the three eight-core arguments to the directories for their corresponding runs. The Spark directory must contain the fit record and one complete event log.

~~~powershell
$eight = "$profiles/cores-08"
python code/summarize_report.py --baseline $baseline --profile-training $profiles --hadoop-logistic $eight --hadoop-forest $eight --spark-profile $eight --output "$run/results/report-tables"
~~~

## Check the report results

Run `python code/verify_reference.py` to check the split manifest. To check the saved report values, supply `--evaluation` with the directory that contains `spark_models.json` and `test_model_comparison.csv.gz`. Supply `--tables` with the directory that contains the CSV files for Tables 4 and 5. The timing check compares saved measurements with the report. New runs can produce different times.
