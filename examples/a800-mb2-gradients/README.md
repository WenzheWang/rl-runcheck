# Localize a first-update gradient difference on two A800s

Two BF16 GRPO restores started from the same checkpoint and produced identical training logprobs and micro-batch losses. The first sampled gradient difference was already present at leaf entry in micro-batch 1, before Autograd or FSDP2 added it to a buffer. On rank 0, micro-batch 2 received identical new gradients at all sampled coordinates. Its retained differences came from the previous buffer. On rank 1, both the previous buffer and the new gradient contributed.

| Sampled boundary | Rank 0 | Rank 1 |
| --- | ---: | ---: |
| Micro-batch 1 incoming gradient. Tensors with any sampled difference | 29 of 36 | 23 of 36 |
| Micro-batch 2 incoming gradient. Tensors with any sampled difference | 0 of 36 | 10 of 36 |
| Micro-batch 2 retained gradient. Tensors with any sampled difference | 29 of 36 | 23 of 36 |
| Change only the prior buffer. Changed tensor samples and maximum absolute change | 29 of 36, 1.49e-8 | 23 of 36, 7.45e-9 |
| Change only the current contribution. Changed tensor samples and maximum absolute change | 0 of 36, 0 | 10 of 36, 2.38e-7 |

The last two rows use the same elementwise FP32 add on captured samples, once from each arm as the anchor. The baseline on each arm reproduced its observed retained gradient. All 72 rank-and-tensor pairs for the first cast and all 72 for the second add reproduced their native results in the on-device sample replay. The two factor counts can overlap.

All 16 selected scoring positions matched before AdamW. Afterward, 12 differed. The maximum absolute difference was 0.0730164 at the sixth selected position of the second scoring trajectory. The two GPU allocations took 384 and 380 seconds, totaling 1,528 A800-seconds or 0.4244 A800-hours.

## What the comparison holds fixed

Both A800 arms restore the same step-51 checkpoint and consume the same frozen step-52 update. The model is Qwen3-0.6B in BF16. The synchronous verl GRPO actor uses two FSDP2 data-parallel ranks and AdamW on the pinned PyTorch 2.14.0 CUDA 13.0 runtime. The audit checks actual trajectory order, training logprobs, loss and token normalization, sampled initial parameter and optimizer state, and the reduction schedule. Fixed scoring trajectories are separate from the training batch.

Each rank samples 24 coordinates per tensor in one query projection from each of the 28 decoder layers, plus the eight tensors used in the earlier update audit. The first two micro-batches run before reduce-scatter. The collector records the gradient entering the leaf accumulator, the previous buffer, any FSDP2 cast or add, and the retained result. It compares the first retained buffer with the second micro-batch's actual accumulator input.

![Local backward, accumulation and fixed-token scoring boundaries](../../docs/mb2-gradient-boundaries.svg)

## Recompute the reported result

Run the example with Python 3.10 or newer from the source tree or the unpacked source distribution. It summarizes the sanitized layer, rank and operation counts on CPU.

```sh
python3 examples/a800-mb2-gradients/summarize.py examples/a800-mb2-gradients/receipt.json
```

The receipt contains aggregate gradient comparisons and score differences. To repeat the device experiment, supply the sealed checkpoint and frozen training and scoring inputs to a pinned verl and PyTorch environment. Restore the same checkpoint twice. Capture one real update per arm with the same instrumentation, physical GPU allocation and micro-batch partition. Use the native backward hooks to sample both sides of leaf accumulation. Replay each observed add or cast on private GPU copies using its original dtype. Reproduce both native outputs in software before running the substitutions. Starting from each arm in turn, keep the current gradient fixed and replace the prior buffer, then keep the prior fixed and replace the current gradient. Compare the two results with that arm's original output.

The CPU summary operates on recorded observations. Native replay parity covers the captured coordinates. The hooks add device work and can change scheduling. A kernel-specific causal conclusion requires an intervention on that kernel. These two restored runs characterize repeatability with this instrumentation. Comparing continuous training with a resumed update and setting an acceptance tolerance require separate controls.

## Follow-up operator trace

The paired first-micro-batch trace covered 7,733 autograd nodes on rank 0 and 7,777 on rank 1. Each decoder layer's query projection had an observed parameter gradient. All recorded node samples matched across these two restores. The trace records up to 24 positions per dense tensor, along with exact offsets and lengths for jagged gradients. The two arms used the same observer. A separate first attempt exposed the collector's node-count and jagged-layout limits. Only the repaired collector's complete pair contributes to these counts.

| Pre-reduction boundary | Rank 0 differing tensor samples | Rank 1 differing tensor samples |
| --- | ---: | ---: |
| First micro-batch retained gradient | 0/8 | 0/8 |
| Second micro-batch retained gradient | 0/8 | 0/8 |
| Third micro-batch retained gradient | 6/8 | 0/8 |
| Fourth micro-batch reduce-scatter input | 7/8 | 6/8 |

The first sampled difference in this pair is the third micro-batch's retained gradient on rank 0, with a maximum absolute difference of 1.02445e-8 over the sampled values. The first micro-batch is the earliest changed sample in the earlier pair above. Probe overhead, scheduling and the sampled coordinates can affect which difference is first visible. The first-update score comparison found 12 differing values at 16 fixed positions, with a maximum absolute difference of 0.0686836.

![Operator diagnosis and recovery acceptance](../../docs/first-update-verification.svg)

### Replay the efficient attention backward with identical operands

A separate two-rank restore reran the native efficient SDPA operator with the live saved operands and incoming gradient unchanged. Each rank checked every dQ, dK and dV element for all 28 nodes in the first and third micro-batches. The first micro-batch had 0 differing nodes on rank 0 and 9 on rank 1. The third had 3 on rank 0 and 0 on rank 1.

Among these measured operators, the earliest selected rank-1 candidate was the dQ output of `ScaledDotProductEfficientAttentionBackward0`. The nearest query projection on its backward edge belongs to decoder layer 19 (zero-based index 18). One of 2,637,824 elements changed. Its absolute difference was 5.68434e-14. This is a controlled operator-level observation. The wider graph trace samples only a few coordinates of each tensor, so the two observations have different coverage.

In the first matched control, the sham measured a two-element difference in the same dQ slot and passed through the native output. The replacement arm's replay at this slot was equal to its own native output, so its guard passed through the native value. After AdamW, 11 of 16 scores differed across the pair, with a maximum absolute difference of 0.03511748. This pair measures variation between runs with no effective replacement.

The second control repeats the same attention backward eight times at that one graph node in both arms. The sham passes through the native tensor. The replacement arm uses the first finite replay dQ tensor with a nonzero difference. Both arms use the original operator inputs. The other gradient slots returned by that operator retain their native tensors. A pair with no nonzero substitution is reported as a no-op.

Seven of eight target replays differed in the second sham. All eight matched the replacement arm's native value, so this control also forwarded the native dQ. The 16 scores agreed before AdamW. After the update, 12 differed with a maximum absolute difference of 0.02462471. This motivated a control that binds two verified native outputs to the same captured operands.

The frozen-output capture produced an alternate in two of eight replays. Compared with the original dQ, the first alternate differed at five of 2,637,824 elements, with a maximum absolute difference of 2.84217e-14. Readback at the immediate consumer confirmed that the capture arm used its original dQ.

The fresh restore requires every byte of the incoming gradient and the saved operands to match before it can return the sealed alternate. This equality check failed, so the hook kept the fresh native output. Both arms finished the same training update and matched at all 16 positions before AdamW. After the update, 11 scores differed, with a maximum absolute difference of 0.06811407. That spread occurred with no applied substitution. The three controls leave the end-to-end contribution of the selected dQ slot unresolved.

### Identify the operand that failed the guard

Three updates reused the same two live actor workers. Before each update, they restored the model, AdamW, scheduler and RNG from the same step-51 checkpoint. The actual loss inputs, loss values, training forward scores and 16 pre-update scoring positions matched. At the selected attention node of the first micro-batch, the only differing field was **dO**, the incoming gradient with respect to the attention output. All 12 other fields matched, including Q, K, V, the saved attention output and log-sum-exp. The new first control and the sealed capture differed in 56,799 dO bytes. Against that first control, the proposed replacement and the second control differed in 1,228,133 and 944,939 dO bytes, respectively. The layout metadata matched. The failed guard from the earlier process did not retain named operand differences, so these counts describe the new experiment.

The incoming gradient mismatch blocked the substitution even within one process. The two native controls differed by up to 0.06102717 in post-update logprob, and the proposed replacement differed from the first native control by up to 0.09082639. Downstream variation was observable with all three arms forwarding native dQ.

### Verify the dQ replacement with fixed dO

A separate A/B/A comparison restored the same checkpoint in the same two actor workers before each update. All three arms passed the same real, previously captured dO to the selected backward node. All 13 operands matched, and the same immediate consumer read back dQ values A, B and A in that order. The two A arms each changed five of 2,637,824 dQ elements relative to their own fresh native output. The largest change was 2.84217e-14. B equaled the fresh native result in the middle arm. The training forward scores and loss values also matched across the three arms.

All 16 fixed positions matched before the update. The observed post-update distances were:

| Compared updates | Positions with different logprob | Maximum absolute difference |
| --- | ---: | ---: |
| First A and B | 10 of 16 | 0.04178745 |
| B and second A | 11 of 16 | 0.05364776 |
| First A and second A | 11 of 16 | 0.06062871 |

The consumer readback verifies a real change at the selected edge. Both A/B score distances are below the observed A/A distance, so these runs do not resolve a post-update effect from the five-element change. This controlled input and output intervention stays outside the recovery tolerance cohort.

### Repeat the comparison in one worker pair

The same worker pair restored step 51 before all 12 updates in four prespecified triplets. All arms held dO fixed, delivered the assigned dQ to the same consumer, and matched the training forward, loss and all 16 pre-update scores. All eight A assignments changed the arm's own native dQ. All four B assignments matched the arm's own native dQ.

| Triplet order | A/A distance | Two A/B distances |
| --- | ---: | ---: |
| A/B/A | 0.05297112 | 0.08591062, 0.03293949 |
| A/A/B | 0.07353187 | 0.06873429, 0.07067949 |
| B/A/A | 0.10258883 | 0.07542753, 0.06147236 |
| A/B/A | 0.12495267 | 0.17194283, 0.06832248 |

Distances here use the maximum absolute FP32 logprob-change difference across 16 fixed positions. Only one of eight A/B distances exceeds the largest A/A distance. The ranges overlap, so the tested dQ change has no consistently separated score effect in this worker pair. The four triplets share workers and characterize this run.

### Follow dO upstream

The immediate producer of the selected rank-1 dO is `TransposeBackward0` at node 5567. Three additional updates restored the same checkpoint in the same actor worker pair. Each trace covered 5,605 nodes including the attention node and fingerprinted 19,683,127,296 logical bytes across their incoming gradients, relevant producer outputs and readable saved fields. The selected dO and the output of the transpose were byte-identical across all three runs. Post-update logprob still differed, by up to 0.08845371 across pairs. These instrumented runs establish the path to the transpose. The earlier dO divergence did not recur under the complete trace, so the trace leaves its producing boundary unresolved.

A second trace deferred digest computation until after the backward pass and limited capture to the nearest 32 hops. Each arm covered 512 nodes and fingerprinted 5,169,536,384 logical bytes, with 34 incoming edges outside the captured window. The target dO still matched across all three arms. The largest post-update score distance in this trace was 0.05635208.

The 20-hop trace that kept the original attention replays observed a dO difference in two of three native-versus-native comparisons. The audit verified zero gradient substitutions. In both differing pairs, the transpose input already differed. The backward trace followed 176 changed edges and reached 22 unavailable predecessor boundaries. The 168-node window confirmed propagation through the transpose. The first operator to produce the difference remains unresolved.

Extending that replay-preserving deferred trace to the complete ancestry covered 5,605 nodes per arm. All three pairs had matching dO. A separate scan found no tensor output byte differences or unavailable producer snapshots on the tracked internal edges. The fixed scores after the update still differed by up to 0.04775041. The narrow trace locates where the observed difference passes through the graph. The complete trace leaves the first producing operator unresolved because the earlier difference did not recur.

### Observe the 22 upstream inputs in groups

The next run interleaved the unchanged 20-hop baseline with observations at three groups of predecessor edges. Each scope ran three times in the same two actor processes. Every arm restored step 51, consumed the same frozen step-52 input and matched all 16 pre-update scores. Device-to-host copies remained asynchronous inside the extra hooks. The audit confirmed zero gradient replacements.

| Observation scope | Added consumer inputs | Available producer outputs at those inputs | Pairs with different dO bytes | Largest post-update logprob distance |
| --- | ---: | ---: | ---: | ---: |
| Original window | 0 | 0 | 2 of 3 | 0.11765 |
| Projection group | 8 | 8 | 3 of 3 | 0.12323 |
| Normalization group | 7 | 9 | 0 of 3 | 0.07751 |
| Residual group | 7 | 8 | 2 of 3 | 0.09923 |

The residual group resolved the two contributions reaching input 0 of node 4924. In both pairs with differing dO, the output of `AddBackward0` node 4904 matched while the output of `ToCopyBackward0` node 5559 differed. The gradient entering that cast already differed. The projection probes also saw differences at the inputs of every newly observed producer in the three differing pairs. These observations trace propagation upstream. The three normalization pairs matched at dO and leave that group unadjudicated for the differing executions. Scope counts describe repeated measurements in one worker pair.

### Trace both residual inputs and bracket adjacent attention nodes

A fresh actor worker pair ran a second set of 12 restores. Each scope ran three times with a fixed set of observation points. The audit again confirmed the frozen input, training forward, loss, pre-update scores and zero gradient substitutions.

| Observation scope | Pairs with different dO bytes | Largest post-update logprob distance |
| --- | ---: | ---: |
| Original window | 0 of 3 | 0.06667 |
| Inputs to the residual merge | 2 of 3 | 0.07507 |
| Four earlier attention nodes ending at 4983 | 2 of 3 | 0.10061 |
| Five later attention nodes starting at 5074 | 2 of 3 | 0.09245 |

The two differing merge pairs already had different gradients entering both contributions to node 4924. Following the cast branch reached three matrix multiplications that also received different gradients. In the earlier-attention scope, all 12 sampled attention outputs matched even when final dO differed. In the later-attention scope, the input gradient and all three output gradients already differed at node 5074, with its readable saved fields matching. These were different pairs of updates. Use the two nodes as landmarks for a new within-pair check before attributing the difference to any intervening operator.

### Close the interval and read its external gradients

The next worker pair captured the complete 89-node backward interval leading to the input gradient of node 5074. Four producer slots enter the interval. They carry one residual gradient from node 4848 and the three attention gradients from node 4983. Each pair compared all four external gradients before comparing the interval output and the final dO at node 5604.

| Observation scope | Compared pairs | Final dO differs | Interval dO differs | Interval dO differs with all four inputs equal |
| --- | ---: | ---: | ---: | ---: |
| Original window | 3 | 2 | — | — |
| Interval and final dO marker | 15 | 15 | 9 | 0 |
| Interval plus original window | 3 | 3 | 3 | 0 |

In every pair with differing interval dO, all four external gradients already differed. Six interval-only pairs had equal external gradients and equal interval dO, while final dO still differed. The interval's observed dO leaves those six downstream differences unexplained. Its largest post-update logprob distance was 0.14660 across the fixed 16 positions, with no gradient substitutions. The result narrows the source investigation and leaves the proposed operator-level intervention unrun.

### Check earlier landmarks in the same updates

A final worker pair compared six restores with the early and late landmarks observed together, three restores with only the early branch probes and the original window, and three restores with the original window alone. All 15 joint-landmark pairs matched at the final dO. All three early-branch pairs differed at the final dO, although the 14 measured early consumer inputs and 16 producer outputs matched in every pair. The largest post-update logprob distances were 0.10122 in the joint-landmark scope and 0.12087 in the early-branch scope.

The four screens recover a propagating difference under several observation scopes. They leave the earliest producing operator unresolved. The compared paths can already differ where they enter a measured interval. Final dO can also differ with the measured interval's output held equal by the native executions. A single-operator substitution needs a repeatable location and verified readback. This follow-up kept all gradient values native.

### Match the complete cut after 5074

The six archival pairs with equal interval inputs and equal dO at 5074 came
from four restores in one worker pair. All six also matched the 11 readable
saved fields at 5074. The first interval did not capture the three outputs
of 5074. On the residual path it captured slot 1 of node 4904, while the
next interval receives slot 0. A comparison of dO alone leaves all four
edges into the next interval unresolved.

The next trace records each complete cut from nodes 4983 through 5497.
Each cut includes the residual contribution and the three attention
gradients. The corresponding next dO gives a separate readback. Match
all four producer outputs within the same pair before expanding a segment.
For a candidate at an operator or a gradient accumulation boundary, locate
the difference on a measured path from that boundary to the segment end.

Twelve restores with all cuts instrumented yielded 66 pairs. In 30 pairs,
the final dO differed. All 30 also differed at 5074 dO and each of the four
earlier cut outputs. This scope did not reproduce the archival condition
of matched upstream values and differing final dO.

The matched-footprint experiment interleaved six restores with the original
93 hooks and six restores that reused those hooks with four added output
readbacks. The original scope reproduced the archival condition in 14 of 15
pairs. The added-readback scope reproduced it in 10 of 15 pairs. In all 10,
slot 0 of node 4904 and all three outputs from node 5074 also matched.
The extra readbacks used 18,464,768 logical bytes per update. They close the
entry to the next segment and keep the earlier difference localized to
the downstream part of the measured graph.

With a fresh worker pair, all 15 reference pairs reproduced the same
pattern, including equality on all four outputs at the 5074 cut. The
companion scope added eight producer hooks for later cuts. Its five
pairs with a different final dO already differed at the earlier cut.
The experiment establishes a reproducible matched entry under the
lighter scope and leaves the later interval unresolved under the wider
scope.

Two single-cut scopes added only two producer hooks apiece. The three
qualifying pairs in the 5283 scope matched that node's dO and all four
outputs at its cut. The three qualifying pairs in the 5497 scope differed
at that node's dO and all four outputs at its cut. Because the two scopes
used different restores, these are separate landmarks for a paired
search. They do not identify a transition in one update.

Joint sampling subsequently measured both cuts in the same updates. All
11 qualifying pairs in that scope had equal dO and four equal outputs at
5283, followed by a differing dO and four differing outputs at 5497.
The scope that also sampled 5390 had zero qualifying pairs. The measured
transition is bounded by the complete 5283 cut and 5497 dO.

The internal trace retained the same endpoint hooks and deferred reads of
the added internal tensors until the first backward returned. A version
change made 22 reads unavailable in the representative expanded arm.
Among nine qualifying pairs with the 5283 cut fixed, node 5390’s dO and
11 readable saved fields matched, as did dK and dV. Its dQ differed and
the exclusive consumer at node 5425 received differing bytes. The audit
traced this edge to the differing 5497 dO. A delayed read can identify a
candidate and still needs a fresh hook-time check before substitution.

The first fresh hook-time confirmation verified delivery of native dQ
at node 5425 in all six sampled restores. Four pairs matched the
original upstream condition, but the input at 5390 already differed
and all three outputs differed in those pairs. The other matched-input
repeat comparisons showed no dQ difference. This experiment did not
start a dQ substitution.

The second fresh worker pair kept the wider interval and moved only the
candidate and consumer reads back to the hook. It also did not reproduce
the matched-input native dQ-only difference across restores. Separately,
the original aten backward at node 5390 replayed the exact operands within
each new run and reproduced a **local** dQ-only difference. The two runs
had 2 of 12 and 3 of 12 such replays. The maximum changes were
1.13687e-13 and 2.27374e-13 respectively, across 2,637,824 dQ elements.
Those replays establish a local effect under fixed operands. The replay
output is separate from the actual native gradient delivered to the
continuing update. A later sensitivity test must verify any replacement
at node 5425 before using post-update scores.

### Compare two dQ outputs after fixing the incoming gradient

An A800 run completed four triplets in the same worker pair. A native
warm-up and a replay at the same aten operator produced two dQ values
that differed at one of 2,637,824 elements by 1.13687e-13. Each
triplet delivered dQ assignment A twice and assignment B once. The
same fixed dO reached the operator in all 12 updates and changed each
update's native dO. The other exposed inputs and actual non-target
output fingerprints matched within each accepted triplet. Node 5425
confirmed all 12 deliveries. Each of the eight A arms received a dQ
different from its own native value. Each of the four B arms received
its own native value.

For each pair, take the largest absolute difference between the two
updates' post-minus-pre logprob changes at the 16 fixed positions.
The four A/A distances range from **0.05228 to 0.14635**. The eight A/B
distances range from **0.04260 to 0.24512**. One of the eight A/B
distances exceeds the largest A/A distance. The ranges overlap, so the
test does not establish a repeatable effect of the assigned dQ on
post-update logprobs. The fixed dO and single worker pair limit the
comparison to local sensitivity. The receipt retains all 12 score
difference vectors and records which assignments changed native dQ.

### Check whether a sparse hook-time trace preserves the candidate

One fresh A800 launch interleaved six established endpoint traces with
six sparse traces that also sampled 5390 and read dQ at node 5425.
Each sparse trace captured bytes during the original callbacks into a
preallocated pinned buffer. It used 11 observed nodes and 171,631,120
bytes per update. The endpoint traces used 97 nodes and 1,041,846,304
bytes per update. Neither scope deferred its tensor reads.

The established endpoint scope reproduced a matched 5283 cut and
different 5497 dO in five of 15 pairs that were screened for the
historical 5074 and 5604 condition. Among the sparse scope's 15 pairs,
five satisfied the historical condition and all five already differed
at the 5283 cut. The sparse trace therefore contributes no eligible
original-hook confirmation of 5390 as the first differing operator.
Keep the existing same-process sensitivity result separate. This
cohort did not start cross-process A/A or single-variable A/B.

### Add only three snapshots to the established endpoint trace

Projecting nine archived positive pairs onto the three values preserved
their diagnostic signature: equal dO at 5390 and unequal dQ at both
5390's output and 5425's input. The new A800 launch kept all 97
reference nodes and compared six reference updates with six updates
that also captured those three values at the original callbacks.
The extra copies used 15,826,944 bytes per update. All six extended
updates verified that 5425 received the native dQ bytes.

The 97-node scope retained **9 of 15** pairs with matching 5283 dO and
all four cut values and differing 5497 dO. The extended scope retained
**0 of 15**. Its five pairs that met the earlier 5074/5604 condition all
shared one update and already differed at 5283 and at 5390's incoming
dO. The extension therefore did not independently reproduce the
5390 signature. The three reads do not cover its saved operands or
the other gradients. The experiment ended without a cross-process
A/A or A/B run.

## Compare a continuous update with fresh restores

A continuous process restored step 50, saved its own step-51 checkpoint and continued through the frozen step 52. Three fresh processes restored that same native checkpoint. All four arms passed the exact training and pre-score gates on the same ordered GPU allocation. Each consumed 32 training trajectories and used a 10,716-token global loss denominator. The scoring evidence occupied 143,783 to 282,605 bytes per arm.

For each pair, compute the maximum absolute difference of FP32 post-minus-pre logprob changes across the 16 selected positions. All three restart-pair distances set the empirical envelope before reviewing the continuous comparisons.

| Restart pair | Distance | Continuous pair | Distance |
| --- | ---: | --- | ---: |
| R1 vs R2 | 0.01826370 | C vs R1 | 0.04934174 |
| R1 vs R3 | 0.04092801 | C vs R2 | 0.06760544 |
| R2 vs R3 | **0.05292034** | C vs R3 | 0.07480037 |

One continuous distance falls within the 0.05292034 envelope, and two exceed it. The predeclared rule returns **mixed, inconclusive**. The example's CPU command also recomputes this threshold and verdict from the paired distance receipt. The three restart pairs share processes, and the 16 scored positions share two trajectories. The result characterizes this checkpoint, input and runtime, and a wider gate needs independent repeats.

### Check the envelope with two held-out restores

R4 and R5 used separate fresh worker processes and passed the original exact gates on the same checkpoint, inputs and two A800s. Their distance was **0.05343413**, above the frozen 0.05292034 envelope. Three of the six new-to-original restart comparisons also exceeded it. Across all five restarts, the largest observed healthy distance was 0.07451534 (R3 vs R4). It describes this cohort. Using it as a pass limit would require independent evidence of coverage. The continuous comparison remains inconclusive. C vs R4 was 0.04431862, and C vs R5 was 0.05366147.

### Revalidate the planning candidate

Freeze the prior healthy maximum of 0.07451534 before starting four new restores. R6/R7 and R8/R9 share no worker process between pairs. All four runs passed the exact input, loss, optimizer and pre-update scoring gates on the same checkpoint and devices. The disjoint pair distances were **0.11079103** and **0.11778724**, so both exceeded the candidate. The largest observed distance across all nine healthy restores was 0.17574102, between R6 and R9. It stays descriptive. Keep the exact structural checks as gates and report logprob distance separately until an envelope has independent validation.
## Verify dQ at the producer and consumer

The two-card BF16 GRPO witness kept the 97-node capture and its relative callback order. Six reference updates and six witness updates used the same step-51 checkpoint and frozen step-52 input. Only attention backward node 5390 and its consumer 5425 received additional byte witnesses. Offline replay uses the source audit's capture-plan and gradient-mask attestations plus anonymous equality labels for original and delayed bytes.

Seven of the 15 witness pairs matched the complete 5283 cut and differed at the input to 5497. Those seven pairs span five updates. For each pair, node 5390 had equal incoming dO, eight saved tensors, three saved scalars and native dK/dV. Its dQ differed, and each value was read back at node 5425. All 78 tensor reads across the six witness updates passed the byte and version checks.

Three fresh worker pairs loaded the earlier sealed native/replay dQ values on the same ordered GPU allocation. The controls held dO fixed and verified saved operands, the observed pre-update state, actual inputs and loss, non-target gradients and the delivered dQ. The two sealed dQ values differ in four of 2,637,824 elements, with a maximum absolute difference of 1.42e-14. The new natural witness pairs qualify the local observation. The older donor supplies the controlled substitution.

| Arm contrast | Different positions out of 16 | Maximum difference in logprob change |
| --- | ---: | ---: |
| A1 / A2 | 11 | 0.05593580 |
| A1 / B | 11 | 0.05191302 |
| A2 / B | 11 | 0.05570424 |

For each token the replay subtracts the pre-update logprob from the post-update logprob, then compares that change across the two arms using FP32 subtraction. Both A/B comparisons share one B update and fall below this single observed A/A reference. The case keeps logprob diagnostic and gates recovery on checkpoint identity, actual consumption, loss denominator and optimizer-step consistency. The same offline command reports the native and controlled results under `full_5390_witness`.

Run `python3 examples/a800-mb2-gradients/verify.py` to check the audited result and six invalid receipt variants. The CPU validation job runs this command from source. The packaging job also extracts the replay files from the built sdist and runs the same checks there.
