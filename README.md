# CS4480 Data-Intensive Computing | Traffic Image Classification

This project classifies MIO-TCD images as vehicle or background. It uses 512,902 labeled images and 1,764 HOG features per image. The server study compares CPU 1, CPU 8, and Spark 8. The Windows study compares conventional CPU execution, Hadoop MapReduce, and Spark at 1, 2, 4, and 8 cores.

## Check the report results

To check the saved results from the course submission, copy its `reference` directory into the project directory. Install the dependencies from either requirements file, then run this command.

~~~text
python code/verify_reference.py
~~~

The check verifies the data splits, the Spark test scores, the server timings, and all 36 Windows timing records. The report timings depend on the host. New runs write their output to the chosen run directory.

## Get the data

Download the original classification archive and keep it as a single TAR file. The data script checks its SHA-256 and checks the labels against the public index. The supplied split manifest records the original image IDs, source classes, pixel fingerprints, and split assignments. The data script checks that identical decoded images stay in one split. Use the same JPEG decoder as the server study for exact pixel values. [MIO-TCD dataset and license](https://tcd.miovision.com/challenge/dataset.html) · [Classification archive](https://tcd.miovision.com/static/dataset/MIO-TCD-Classification.tar)

| Split | Images |
| --- | ---: |
| Train | 359,463 |
| Validation | 76,980 |
| Test | 76,459 |

## Rebuild the server study and figures

Use the server environment from the report setup. It used Linux, Python 3.11.5, Java 17, and Pillow with IJG JPEG 9e. Set JAVA_HOME to the JDK. The main Spark fit uses a 40 GiB driver heap. Use a run directory with room for the feature files and Spark work files.

~~~bash
conda create -n traffic-server python=3.11.5 pillow=9.4.0 jpeg=9e
conda activate traffic-server
python -m pip install -r requirements-server.txt

archive=/absolute/path/to/MIO-TCD-Classification.tar
run=run/server
python code/course_data.py --root "$run" --archive "$archive"
python code/prepare_parallel_cpu.py --root "$run"
python code/spark_models.py --root "$run"
python code/analyze.py --root "$run" --archive "$archive"
python code/figures.py --root "$run"
python code/benchmark_spark_hog.py --root "$run"
python code/benchmark_spark_training.py --root "$run"
python code/benchmark_cpu_control.py --root "$run"
python code/export_spark_hog.py --root "$run"
~~~

The model script selects the Spark configurations on validation. The analysis scores the held-out test set and uses Spark logistic regression for the decision figures. Its vehicle threshold is greater than 0.50. The HOG export checks all 64 partitions against the full HOG timing runs. Use a fresh run directory for a new complete study.

## Rebuild Appendix B on Windows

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
python code/benchmark_parallel_cpu.py --root $run --output "$run/results/local" --scratch $scratch --cpu-ids 0 2 4 6 8 10 12 14 --resume
python code/summarize_parallel_cpu.py "$run/results/local"
~~~

The summary writes the elapsed times, speedups, validation scores, and scaling plot. Each speedup uses the one-core time for the same method as its baseline.

## Rebuild the supplementary timing tables

The supplementary tables show how long one task was in progress and how long two or more tasks overlapped. Use the Windows setup above to record Hadoop counters and Spark events. Use a fresh output directory after you prepare the features.

~~~powershell
$profile = "$run/results/profiling"
python code/benchmark_parallel_cpu.py --root $run --output $profile --scratch $scratch --cpu-ids 0 2 4 6 8 10 12 14 --cores 8 --methods hadoop spark --stages logistic forest --repeats 1 --spark-memory 10g --profile-hadoop-training --spark-event-log "$profile/spark-events"
python code/summarize_model_overlap.py $profile $profile $profile --output "$profile/tables"
~~~

The summary writes the two training tables as Markdown and CSV. The timers can change the measured run time. Record new results with the profiling setup and the host used for that run.
