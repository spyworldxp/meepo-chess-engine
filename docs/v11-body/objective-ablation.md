# Objective ablation (predeclared before new v11 test)

The first calibrated-residual body did not beat zero validation composite.
To separate score calibration from learned positional preference we freeze
two more full-body fits using only previously designated train/validation
data:

1. Direct raw teacher-score residual, stronger joint ranking (weight 0.6),
   3 static + 9 joint epochs, seed 118719.
2. Calibrated residual, stronger ranking-dominant objective (weight 1.0),
   3 static + 9 joint epochs, seed 118720.

Both use the same full learned sparse hidden architecture and quantized
validation criterion: difference in within-root pair cross entropy plus
0.05 times calibrated static MAE difference in units of 400 cp.
We compare their frozen candidates with the initial calibrated prototype under
that common validation score and the true zero-residual baseline. The fresh
deeper 24-shard v11 ranking cohort remains inaccessible to model selection.
If zero is better, preserve the best nonzero prototype for actual performance
evaluation and explicitly reject promotion. Further training choices must not
be made from this fresh test or from game outcomes.
