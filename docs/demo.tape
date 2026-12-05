# Records docs/demo.gif from `make demo`. Run from the repo root, with `make up` (or `make serve`),
# `make snapshot` and week 1's MLflow running:
#     vhs docs/demo.tape
# Under vhs the run takes about 2 min 50 s (vhs's Chromium competes for CPU); PlaybackSpeed 2.5 shows it in
# about 70 s. Status 2026-12-05: the recording works but ffmpeg's render is OOM-killed with about 2 GB free
# (exit "signal: killed"); stop week 1's stack after the API has loaded the model, then re-run.

Output docs/demo.gif

Set Shell "bash"
Set FontSize 14
Set Width 1300
Set Height 760
Set Framerate 10
Set Padding 16
Set TypingSpeed 40ms
Set PlaybackSpeed 2.5
Set Theme "Catppuccin Mocha"

Hide
Type "export PS1='$ ' && clear"
Enter
Show

Type "make demo   # skew test, training path vs live API, replay window"
Sleep 500ms
Enter

# Beat 3 prints the last line; allow for a cold Feast retrieval and model download.
Wait+Screen@180s /HTTP 422/
Sleep 4s
