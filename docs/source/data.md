# Data and its formats

## Finding data in the cluster

Which mice trained, when, and on what? `io.sessions` answers it in a few
seconds, without downloading any trial. It reads two light things that the
village saves about each session:

- the **name of its file**,
  `<project>/sessions/<subject>/<subject>_<task>_<YYYYMMDD_HHMMSS>.csv`: who
  trained and when,
- its line in the **`sessions_summary.csv`** of its setup: trials, water,
  weight and all the settings, with the training stage and the notes written by
  hand (`observations`, e.g. the injections).

```python
from lecilab_behavior_analysis.io.sessions import (
    list_cluster_sessions, load_sessions_summaries, subjects_overview,
)

sessions = list_cluster_sessions()  # one row per session: project, subject, task, date, megabytes, folder
summaries = load_sessions_summaries()  # one row per session: setup, trials, water, weight, settings...

# one row per mouse, the most recently trained first
subjects_overview(summaries, sessions, since="2026-07-25")
```

| Column of `subjects_overview` | Meaning |
|---|---|
| `project`, `subject` | The project is only known from the files (`sessions`): a box is shared by several projects, and so is its summary. |
| `first`, `last` | Its first and last session (between `since` and `until`, if given). |
| `sessions`, `trials` | How many. Sessions that are in no summary count, but without trials. |
| `setups`, `stages` | Boxes and training stages, in the order it went through them. |
| `notes` | Sessions with a note written by hand. |
| `megabytes` | Size of its trials: what a download would take. |

Both folders of the cluster are searched (`io.server.CLUSTER_FOLDERS`: the
current projects and the archive), and a session that is in both appears once.
A folder that cannot be read is skipped with a warning that says why
("Permission denied", "Connection timed out"...). It needs the ssh access of
`io.server.get_idibaps_cluster_credentials`; on the cluster itself it reads the
folders directly. Without access, `load_sessions_summaries(cluster=False)` reads
the summaries in the data folder of this computer.

### The notes: injections and other manipulations

The settings of each session are in the `settings` column, and
`io.settings.session_settings_table` turns them into columns:

```python
from lecilab_behavior_analysis.io.settings import session_settings_table

table = session_settings_table(summaries, "NUO057")
table.loc[table["observations"] != "", ["date", "current_training_stage", "observations"]]
```

To add a note to every trial, merge by `subject` and `date` (the start of the
session, the same in the trials).

### Copying the trials

```python
from lecilab_behavior_analysis.io.server import download_subjects

download_subjects({"COT_cannula_GAD2_data": ["NUO057", "NUO060"]})
```

It copies `<subject>.csv` of each mouse to the data folder in one `rsync`, which
only sends what changed since the last time. An older local copy is replaced.

## Preparing the trials

Each trial row has the task settings, the states and the events of the
trial (`Port1In`, `STATE_stimulus_state_START`..., saved as text such as
`"[1.2, 3.4]"`). `preprocessing.prepare` turns them into the columns every
analysis uses:

| Column | Meaning |
|---|---|
| `year_month_day`, `trial_of_day`, `total_trial` | Day, trial number in the day and in the whole history of the subject. |
| `first_choice`, `last_choice`, `last_choice_before_stimulus` | Side poked (left / right). |
| `roa_choice`, `roa_choice_numeric` | Repeat or alternate the previous choice. |
| `miss_trial`, `early_pokeout` | No choice; left the center port too early. |
| `reaction_time`, `time_between_trials`, `trial_duration` | Seconds. |
| `port2_holds` | Duration of every center poke of the trial. |

The event columns are read once, with a fast parser, and shared by every
column above. `prepare` only adds what is missing.

`port2_holds` has **all** the center pokes of the trial: those that were too
short, the one that completed the hold, and any poke after it.

## The cloud of tones

`auditory_stimulus` has the loudness of every tone of the trial, as text.
`metrics.sound.cloud_of_tones_levels` reads many trials into one array, for
example to study which moments of the sound drive the choices:

```python
from lecilab_behavior_analysis.metrics.sound import cloud_of_tones_levels, tones_evidence

levels, frequencies = cloud_of_tones_levels(df["auditory_stimulus"])
# levels: trials x frequencies (low to high) x time bins, in dB; 0 without a tone, NaN without sound
evidence = tones_evidence(levels)  # trials x time bins: high minus low tones
```

These columns are most of the size of the files: read the trials without them
(`usecols`) if you do not need the sound.

Which tones does the mouse use? Two ways:

- `metrics.sound.choices_by_tone_counts(df)` only needs the light column
  `auditory_real_statistics` (the number of low and high tones of each
  trial): how often the mouse goes left from the hard trials with the fewest
  to the most tones of each kind. It is in the training history, the
  overview of the daily report and the explorer.
- `models.kernels.frequency_kernel` and `models.kernels.temporal_kernel`
  give the weight of each frequency, or of the low and high tones of each
  moment of the sound, from `cloud_of_tones_levels` (logistic regression of
  the choice on the residual tones, with the side, the difficulty and the
  last trial in the model; see the module for the method).

```python
from lecilab_behavior_analysis.models.kernels import frequency_kernel, temporal_kernel

levels, frequencies = cloud_of_tones_levels(mouse["auditory_stimulus"])  # one mouse
weights = frequency_kernel(mouse, levels, frequencies)  # above 0: pushes to the left
kernel = temporal_kernel(mouse, levels)  # ms, low, high
```

## Format changes

The tasks have changed what some columns mean over time (for example,
`visual_stimulus` went from (correct, incorrect) to (left, right), timeouts
are saved with `correct` empty, and old modality names such as `auditory_cot`
or `auditory_locaPT` are read as the current ones). Old rows cannot be
rewritten, so every change is described, with the function that reads both
versions, in `data_format_changes.py`. Add new changes there.

Each village started running the new task code on a different day
(`NEW_TASK_CODE_SINCE` in that file: village06 on 2026-11-09, villages 01, 02,
04 and 05 on 2026-11-25 at 14:00). Each row is read according to its date and its
village (`system_name`). A village that is not listed, such as a new one, is
read in the newest format; when a village with old data is updated, add the
moment it was updated to that list.

Trials recorded with the deprecated `use_sound_location` option (a cloud of
tones played from the side of the reward, project COT_unilateral_sound) are
read as the modality `auditory-local-cot`: their cue was where the sound came
from, not its frequency.

The setting `ambiguous_beginning_time` (0.05 s of all frequencies at the start
of the sound) has been in the session settings since 2025-05-05, but the task
never applied it: every cloud of tones recorded until now carries evidence
from its first tone, whatever the settings say. The fix (auditory-task-python
78ce494) is not deployed yet. `ambiguous_beginning_applied(date)` says whether a
trial really had the ambiguous beginning; when the fix runs on the villages,
set `AMBIGUOUS_BEGINNING_SINCE` to that date and leave the first 2 time
positions out of temporal kernels from then on.

Performance counts timeouts as errors everywhere (`correct_as_number`).

## Setups

A project can train its subjects in several boxes. `io.loading.find_setups`
lists the folders of a project with an `events.csv` or a
`sessions_summary.csv`, and `load_project_logs` reads all of them together
(sorted by date, without the rows repeated in several files).

## Session settings

The village saves the settings of every session (training stage,
difficulties, punishment, reward...) in the `settings` column of each
setup's `sessions_summary.csv`, and in a `.json` file next to the session
(`sessions/<subject>/<subject>_<task>_<YYYYMMDD_HHMMSS>.json`). A session's
settings and trials are matched by subject and date (the start of the
session).

```python
from lecilab_behavior_analysis.io import settings
from lecilab_behavior_analysis.io.loading import load_project_logs

_, summary, _ = load_project_logs("COT_cannula_GAD2_data")
table = settings.session_settings_table(summary, "NUO057")  # one row per session
settings.changing_settings(table)  # the settings that changed at some point
settings.print_session_settings("COT_cannula_GAD2_data", "NUO057", "2026-04-09 04:01:23")
```

`print_session_settings` lists the changes since the previous session first:

```text
NUO057, session of 2026-04-09 04:01:23
3 changed since the previous session (*)
* current_training_stage   TwoAFC_visual_hard   (was TwoAFC_visual_easy)
* hard_trials_on           True   (was False)
* medium_trials_on         True   (was False)
  ambiguous_beginning_time 0.05
  ...
```

`get_session_settings` looks for one session in the summaries, then in its
`.json` file, and finally copies that file from the cluster (rsync over
ssh) if this computer can reach it.

To see how the settings change through training, together with the choices,
`metrics.choices.get_choices_by_difficulty_matrix` gives the proportion of
left choices by correct side and difficulty in each session, and
`plots.training_matrix_plot` draws it with some settings as rows above it
(`io.settings.settings_for_sessions`).
