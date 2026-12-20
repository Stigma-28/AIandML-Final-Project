"""Settings of one experiment. The values below are the final model (experiment 6, seed 42).

Change them to repeat another experiment, then run p2 -> p3 -> p5 again:
  experiment 0  ALIGN = "none",     EXTRA_TRAIN = False
  experiment 1  ALIGN = "none"
  experiment 2  ALIGN = "sequence"
  experiment 3  ALIGN = "sequence", HEIGHT_ONLY = True
  experiment 4  ALIGN = "sequence", MODEL = "lstm"
  experiment 6  (the values below)
  experiment 7  ALIGN = "sequence", LIMB_SHIFT = 0.2
Experiment 5 is not trained: it averages the probabilities of experiments 2 and 3.
"""

SEED = 42             # the report uses 42, 0 and 1
EXTRA_TRAIN = True    # add the 5 front-view squat videos to the training side
ALIGN = "video"       # turn the body to one direction: "none", "sequence" (every 30 frames) or "video" (once per video)
HEIGHT_ONLY = False   # use only y (height) of every keypoint
MODEL = "mlp"         # "mlp" or "lstm"
LIMB_SHIFT = 0.0      # data augmentation: move random arms and legs up to this distance (m)
