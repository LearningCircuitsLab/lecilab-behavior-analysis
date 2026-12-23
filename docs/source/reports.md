# Daily reports

`reports.overview` has one function per cell of the overview of the daily
report ([village-report-generator](https://learningcircuitslab.github.io/village-report-generator/documentation/)).
They never raise: if something fails, they return a figure with the error,
and the failure is recorded so that the report can list it
(`overview.failed_cells()`, `overview.problems_table(...)`).

| Function | Shows |
|---|---|
| `tv_report_table(events, sessions_summary, hours=24)` | Detections, sessions, trials, water and weight of each subject in the last hours, with the numbers to look at in colour. |
| `trials_by_stage_table(df)` | Trials of each subject in each training stage. |
| `last_days_table(df, n_days=3)` | Trials, performance and preferred side of each subject in the last days, in colour. |
| `performance_over_trials_figure(df)` | Performance of every subject through its trials (interactive). |
| `box_occupancy_figure(df)` | How much of each day the box was used, at what time, and who follows whom (an arrow from A to B: B started a session right after A). |
| `strategies_figure(df, hours=48)` | Win-stay / lose-switch and bias of each mouse in the last hours, a point per mouse. |
| `stage_performance_figure(df, bin_size=100)` | Performance against the trials done in each training stage (Habituation left out): the mean of the mice, and each mouse. |
| `cohort_trials_and_performance_figure(df)` | Trials and performance per day of the cohort, by training stage. |
| `problems_table(problems)` | The panels and cells that could not be generated. |

### Colours of the tables

Red is "look at this mouse today", orange "keep an eye on it". The limits are
in `reports/flags.py`, and the text under each table says them.

| Number | Red | Orange |
|---|---|---|
| Water in 24 h | under 400 μl | under 500 μl |
| Sessions in 24 h | 0 | 1 |
| Trials | under 100, or under 50% of the usual | under 150, or under 70% |
| Weight | 10% below the usual | 7% below |
| Side of the choices | over 75% to one side | over 65% |
| Performance | 50% (chance) or less, and a gradient to green at 85% | |

The usual value is the median of the previous 7 days of the same mouse. The
mice that worked in those 7 days stay in the table even if today they were not
detected. A line above the table says if every mouse of a box is low (look at
the box), or if all their weights changed by more than 20% (look at the scale).

![Cohort](_static/examples/cohort.png)

![Box occupancy](_static/examples/box_occupancy.png)

![Strategies](_static/examples/strategies.png)

![Performance in each stage](_static/examples/stage_performance.png)

Each mouse has the same colour in every cell (`subject_colors`), and every
figure takes `style=` (see [Styles](styles.md)).

Any function can be made safe in the same way:

```python
from lecilab_behavior_analysis.reports.overview import never_raises

@never_raises("My figure", "matplotlib")   # or "plotly"
def my_figure(df):
    ...
```
