# Figures

The images on this page are drawn from the sample data of the repository
(`sample_data`) by the current code every time the documentation is built.

## Training history of a subject

`figures.subject_progress(df, perf_window=100, events_df=None)`: calendar of
trials, training times, performance by difficulty, trials and water per day, performance
by trial type, bias, center port, reaction times and engagement (needs the
events).

![Subject progress](_static/examples/subject_progress.png)

The performance through the trials is drawn in blocks: each point is the mean
of consecutive trials of the same stage and difficulty. The x axis has a
fixed number of points, so the trials per point (in the title) adapt to the
length of the data, with a minimum of 20, and a day and a year are
equally readable
(`metrics.performance.get_performance_in_blocks`). There are about 100 points
at most. The performance by trial type follows the same rule, and so do the
plots against the date (center port, reaction times), whose blocks are
stretches of time with at least 10 trials (`metrics.timing.add_time_blocks`): a few days are seen
within the day, and the shades are the 5-95 percentiles of each block. In the
engagement plot each point has at least one session.
The dashed line of the center port is the holding time that the task required;
in the summary of a session it is a vertical line on the histogram of the
holds, with a band if it changed. `perf_window` is only the
rolling window of the repeat / alternate panel.

## Summary of a session

The performance is a running window, whose size (in the title) adapts to the
trials of each line: 20 trials, down to 10 if there are few (under 80), and
more if there are over 500, so that the line is not jumpy
(`metrics.performance.get_running_performance`). `perf_window` is the window
of the repeat / alternate panel.

`figures.session_summary(df_of_one_day, perf_window=50)`. It has one
psychometric panel per stimulus modality of the trials (two in multisensory
sessions); with only one, the performance by repeat / alternate on its left
is wider. Sound location trials (`auditory-local-wn`) are plotted against the
sound level, positive for sounds on the left.

![Session summary](_static/examples/session_summary.png)

## Panels and layouts

A figure is a `Layout`: rows of panels, each with a relative width. A panel
is a small function that draws one plot on the axes it is given, and lists
the columns it needs:

```python
import pandas as pd
from lecilab_behavior_analysis.figures import FigureData, Layout, NotApplicable, Row, panel, render
from lecilab_behavior_analysis.figures import panels as p

@panel("trials per day", needs={"year_month_day"})
def trials_per_day(data, ax):
    counts = data.df.groupby("year_month_day").size()   # data.df: the prepared trials
    ax.bar(pd.to_datetime(counts.index), counts.values)
    ax.set_ylabel("Trials")

@panel("broken plot", needs={"year_month_day"})
def broken(data, ax):
    raise ValueError("this panel has a bug")

@panel("optogenetics", needs={"year_month_day"})
def optogenetics(data, ax):
    if "opto" not in data.df.columns:
        raise NotApplicable("No optogenetics in these sessions")
    ...

layout = Layout([Row([(p.subject_summary, 1), (trials_per_day, 2)]),
                 Row([(broken, 1), (optogenetics, 1), (p.subject_performance, 1)])],
                width=12, height=6)
fig, problems = render(layout, FigureData(df, perf_window=100))
```

![A layout with a panel that fails](_static/examples/custom_layout.png)

`render` never stops because of one panel:

- a panel that raises shows a red *Could not generate ...* box, the error is
  logged, and it is returned in `problems` (the daily report lists them);
- a panel that needs a column the data does not have does the same, without
  running;
- a panel with nothing to show for this data raises
  `NotApplicable("message")`, which shows the message in grey (not a problem).

To add a plot to the standard figures, write the panel in `figures/panels.py`
and add it to a row in `figures/layouts.py`. Panels that need the same table
can compute it once per figure with `data.cached(key, function)`. A panel can
use several axes with `split_cell(ax, nrows, ncols)`.
