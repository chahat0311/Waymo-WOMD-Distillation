# Demo video

Two steps. The first runs where the trained checkpoints are; the second runs anywhere.

```bash
# 1) on the lab machine (needs runs/ + data/processed + data/embeddings + results/distill.csv)
python scripts/08_export_demo.py            # picks arch + best distilled variant from distill.csv,
                                            # ranks test scenes, writes results/demo/demo_scenes.json (~0.5 MB)

# 2) on any laptop (numpy + matplotlib + ffmpeg only)
python demo/render_video.py results/demo/demo_scenes.json --stills      # 3 PNG keyframes, a few seconds
python demo/render_video.py results/demo/demo_scenes.json \
       --out demo.mp4                       # ~50 s, 1080p, ~1 min to render
python demo/render_video.py results/demo/demo_scenes.json --scene 2     # try the next-ranked scene
```

Scene ranking: full 8 s future observed, ego moving (> 2 m/s), student beats baseline, teacher no worse than
baseline. Score = gain over baseline − ½·|student − teacher| − 0.15·student error, plus a bonus for
non-straight maneuvers and for students under 2 m. Options: `--arch`, `--variant`, `--seed`, `--n`.

Storyboard: title → question → scene with 1.1 s history → baseline | teacher (+ WOMD-R text) | student
rolling out 8 s → how distillation works → test-split bars (mean over seeds, % of gap recovered) → end card.
