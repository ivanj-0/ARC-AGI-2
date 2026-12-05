# Solving ARC-AGI-2 with a coding agent and four L4s

My best ARC-AGI-2 submission scored **69.31% on the private test set** using Qwen3.8-Flash-Next and a coding agent on four NVIDIA L4 GPUs. I started with a quantized checkpoint and did no additional fine-tuning.

I submitted this version before the deadline, but it was still pending when final selection closed. My official result was **58th place with 58.33%**.

### TL;DR

- Built a coding harness around Mini-SWE-Agent that automatically tested each Python solution against the examples and gave the model feedback to improve it.
- Chose Flash-Next over Qwen3.8-27B because it solved more puzzles with considerably fewer tokens, despite generating them more slowly.
- Optimized vLLM to run Flash-Next on four L4s through expert pruning, quantization, pipeline parallelism and better cache management.
- Dynamically allocated the available compute across puzzles. One of the most reliable ways to improve accuracy was simply giving the model another independent attempt.

### How to read the scores

I gave each puzzle equal weight. If I got two of a puzzle's three test grids right, I earned two thirds of a point. A grid counted only if every cell matched. One attempt could produce several programs, and the harness could submit up to two different answers per test grid.

I used 30 public puzzles (45 grids) for the first API comparison and all 120 (172 grids) for the larger tests. The six-hour run used those same public puzzles on four L4s. Kaggle gave the solver 12 hours for 240 hidden puzzles.

## Getting started

I saw a few people getting really good results on ARC-AGI-2 using coding harnesses and wanted to try building one myself.

With the [standard ARC Prize prompt](https://github.com/arcprize/arc-agi-benchmarking/blob/main/src/arc_agi_benchmarking/prompts/system_prompt.txt), the model is given a few input and output examples and asked to generate the final grid directly. Qwen3.8-27B scored around 39% on the public evaluation set. ARC Mutants reported around 58% grid accuracy with Flash-Next.

The nice thing about ARC is that the examples already act as unit tests. You can ask the model to write a Python function, run it against the examples, give it feedback and let it iterate until it finds a rule that works.

I initially started with Codex but didn't see much improvement over a simple [Mini-SWE-Agent](https://github.com/SWE-agent/mini-swe-agent) setup. I also found it much easier to experiment with different prompts, tools and feedback using Mini, so I built my harness around it.

My initial results with a coding harness were quite promising.

| Model | Direct output | Coding harness |
|---|---:|---:|
| Qwen3.8-27B | ~39% | ~60% |
| Qwen3.8-Flash-Next | ~58% | ~88% |

These were rough comparisons across different evaluation settings and token budgets. The coding runs also used considerably more compute than I would have available on Kaggle.

The next question was how much of that performance I could retain within 12 hours on four L4s.

## Why I chose Flash-Next

I started with Qwen3.8-27B, then optimized both models in parallel. Flash-Next scored higher, but 27B generated tokens much faster on four L4s. I wasn't sure which would solve more of the 240 puzzles in Kaggle's 12 hours.

I tested both models through their APIs using the same harness and 30 public puzzles. At each reasoning setting, I gave them two attempts per puzzle. Some puzzles had more than one test grid, so there were 45 grids in all. Each puzzle counted equally toward the score.

| Model and reasoning effort | Score | Correct grids | Total output tokens | Tokens per correct grid |
|---|---:|---:|---:|---:|
| 27B Low | 52.78% | 21/45 | 7.03M | 335K |
| 27B XHigh | 59.44% | 26/45 | 7.45M | 287K |
| Flash-Next Low | 70.56% | 31/45 | 3.96M | 128K |
| Flash-Next XHigh | **80.00%** | **35/45** | **3.63M** | **104K** |

At XHigh, Flash-Next got nine more grids right while using about **51% fewer output tokens**, including reasoning.

### How much of that score would fit in 12 hours?

I replayed the first attempt from each XHigh run at different token limits. At each cutoff, I kept only programs the model had already saved. The harness could still pick two answers per test input from different versions of the program.

![Flash-Next led at all six cutoffs. At 64,000 tokens it scored 62.78% against 20% for 27B.](figures/token-budget.png)

At 64,000 tokens, Flash-Next got 27 of 45 grids right and scored **62.78%** with each puzzle weighted equally. At the same cutoff, 27B scored **20%**. On many puzzles it still hadn't saved a usable program. I applied the cutoffs after the runs finished.

Many attempts finished early, so I used the average tokens per puzzle to work out the speed I needed. I multiplied that average by 240 puzzles and divided by 41,400 seconds, assuming 11.5 hours of solving time.

At the largest limit, Flash-Next averaged 63,580 tokens per puzzle. I'd need about **369 tokens per second** to repeat that workload on 240 puzzles. For 27B, the average was 122,343 tokens, or **709 tokens per second**.

The 64,000-token limit looked more practical. Flash-Next averaged 43,578 tokens per puzzle, so I'd need **253 tokens per second** across all four GPUs. Even with that limit, it outscored 27B at 196,608 tokens.

That's why I started putting most of my effort into Flash-Next. I measured 253 tokens per second with Flash-Next and 406 with 27B. Both tests had 16 active sessions, but the workloads differed. I still needed to see how Flash-Next would do over a full Kaggle run.

### Did that hold up on all 120 public puzzles?

I also tested both models through the API on the full public set, with one attempt per puzzle at XHigh. Flash-Next solved **20 more puzzles completely** and used about **61% fewer output tokens** per puzzle.

| Public evaluation | Flash-Next | 27B |
|---|---:|---:|
| Score | **54.44%** | 36.94% |
| Puzzles solved completely | 63/120 | 43/120 |
| Correct grids | 88/172 | 59/172 |
| Average output tokens per puzzle | 38,070 | 96,557 |
| Output limit per puzzle | 49,152 | 128,000 |
| Context window | 65,536 | 262,144 |

I gave 27B a larger token budget because it ran faster on the L4s. Even with that extra room, it couldn't close the gap. These scores are from the API runs, separate from the Kaggle leaderboard.

## How the harness worked

I built the harness around Mini-SWE-Agent, a software engineering agent. For each puzzle, I asked the model to write one Python function that could solve all the examples and then apply the same rule to the test inputs.

Each attempt started in its own sandbox, an isolated workspace I set up with nsjail. I put the example pairs and the test inputs in a JSON file. The test answers stayed hidden.

Mini gave the model a Bash shell and sent the output of each command back to it. The model could use Python, NumPy and SciPy to explore an idea before writing a solution. For example, it could count the shapes in each grid and check which ones moved.

I asked the model to save a first draft early, even if it was incomplete. The idea was to leave enough tokens to test the program, inspect the mistakes and fix them.

The model never had to ask for a check. After each Bash command, the harness looked at `solution.py`. If it saw a new version, it saved it and ran it on the examples and test inputs in a fresh sandbox.

The harness added the results to the Bash output before the model's next turn. For each example it reported whether the dimensions matched. If they did, it counted the wrong cells and showed up to 12 of them with their positions, predicted colors and expected colors.

I kept every distinct version I saw after a command. If the next edit broke a working rule or the model ran out of tokens, I could still use an earlier version.

### What a revision looked like

In this puzzle, the path between the blue squares turns gray. Red squares along that path turn green. Both ends have to stay blue.

![First example of puzzle 7b0280bc. The yellow outlines mark four wrong cells in the first program, eight after the first edit and none after the second.](figures/program-revisions.png)

Flash-Next found the right path but turned one blue square green. The program had traced the path backwards, so the blue square was first in its list. The first edit dropped the last square instead. That left a red square untouched and doubled the errors from four to eight cells on each example.

The next edit skipped the first square. That version got all three examples and the unseen test grid right.

### How often did revisions help?

I went back through all 156 programs Flash-Next saved in the 120-puzzle XHigh run. It had one attempt per puzzle.

| What happened | Puzzles out of 120 |
|---|---:|
| Saved at least one program | 76 |
| First program passed every example | 48 |
| At least one version passed every example | 73 |
| Final predictions got every test grid right | 63 |

On **21 of the 63 puzzles** Flash-Next solved, the first program missed at least one test grid and a later version got them all right. I can't tell from this run how much the feedback alone helped. In three of those cases the first program already passed every example, so the harness had no mistakes to point out.

For each test input, I ranked programs by how many examples they solved exactly and picked two different predictions whenever possible.

## Testing the harness with Luna

I had some OpenAI credits available, so I tried GPT-6 Luna Max through the API. Its results on the public puzzles were close enough to Flash-Next XHigh that I could use Luna to test harness changes without waiting for a full Kaggle run.

On puzzles both models consistently solved, Luna used fewer reasoning tokens on average. So I checked the token budgets separately on Flash-Next.

### What I tried

I spent quite a bit of time experimenting with different tools and prompts.

I went through the programs generated by a larger model, GPT-6.1 Sol, across all 120 public puzzles and identified algorithms it repeatedly implemented from scratch. I used these to build a reusable Python toolkit for things like connected components, shortest paths, shape transformations and pattern matching.

I tested a smaller version of this idea with Luna. Interestingly, it rarely used most of the available functions and often preferred writing its own implementations.

I also experimented with replacing Bash with dedicated Python and editing tools, providing images alongside numerical grids, precomputing useful grid properties, rotating and flipping puzzles, and prompting the model to double-check its solutions.

Some of these changes looked promising in individual runs, but I couldn't reproduce most of the improvements consistently. I ended up keeping the harness fairly simple.

The most reliable improvement came from giving the model another independent attempt at the same puzzle.

## One long attempt or two shorter ones?

On the 30 puzzles, a second attempt gave 27B five more correct grids. Flash-Next got 35 grids right either way. I wanted to test this on a larger set.

A program can pass every example and still get the test grid wrong. At that point the verifier has nothing left to flag. A fresh attempt might find a different rule.

I gave Luna a second try with just the original puzzle. The harness could choose programs from either attempt. It still had two guesses per test input.

Across the 172 test grids, the number correct went from 94 to 108 in one run and 90 to 104 in the other. That's **7.36 percentage points** each time when every puzzle counts equally. It also took roughly twice as many tokens.

Would one longer attempt have done just as well? I tested 15 configurations twice each on the same 120 puzzles. A single attempt with a target of 65,536 output tokens averaged 56.32%. I then tried three ways to split a target of 98,304 output tokens per puzzle.

![Luna averaged 61.11% with one long attempt, 63.54% with an uneven split and 66.39% with two fresh attempts of 49,152 tokens each.](figures/luna-retries.png)

Splitting the same token target evenly across two independent attempts raised Luna's average score from **61.11% to 66.39%**, a gain of **5.28 percentage points**.

## How I split the 12 hours

I didn't want to spend time retrying one puzzle while another was still waiting for its first turn. Once the last puzzle had a worker, free workers could start retries while longer first attempts were still running.

For the first ten minutes, new attempts got a limit of 196,608 output tokens. After that, the scheduler estimated how many tokens the GPUs could still generate using the average speed so far. It allowed for work in progress and set aside a 20-minute buffer.

The scheduler picked a limit between 32,768 and 196,608 tokens for each new puzzle. Since many attempts finished early, I assumed they'd use 36.5% of their limit on average. For example, with 24,000 tokens left per puzzle on average, I could set the limit at 65,536 and give harder puzzles more room.

### Which puzzles got another try?

I wanted to prioritize puzzles where the first attempt was most likely wrong. An obvious starting point was puzzles where no program passed every example.

But passing all the examples didn't necessarily mean the model had figured out the right rule.

I looked at three earlier runs on the public puzzles and found that the number of tokens it took to produce the first passing program was a useful indicator of how reliable the answer was.

| Tokens to first passing program | Correct answers | Accuracy |
|---|---:|---:|
| Up to 98K | 233/277 | 84% |
| 98K to 131K | 25/36 | 69% |
| Above 131K | 12/22 | 55% |

I also replayed different retry strategies using saved runs. Retrying only puzzles that failed the examples left quite a few recoverable answers on the table.

So I prioritized puzzles where no program passed, followed by those that took the most tokens to find a passing program.

I also had to be careful about starting retries too late. In one earlier GPU run, all five retries started in the last 72 minutes ran out of time. Even relatively easy puzzles needed around 39K tokens to produce a passing program.

I ended up stopping new retries roughly an hour before the deadline, including the 20-minute buffer.

## Running Flash-Next on four L4s

I had 12 hours to solve 240 puzzles, which worked out to three minutes of the entire machine per puzzle. Based on my earlier experiments, I needed around 253 tokens per second for the 64K configuration and 369 tokens per second for the larger token budget.

I started with [dfranzen's W4A16 Flash-Next checkpoint](https://www.kaggle.com/models/dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple/transformers/default/1) and used vLLM for inference.

Getting the model to fit was only part of the problem. I also needed enough memory to run multiple puzzles simultaneously, each with a growing conversation containing the model's reasoning, Python programs, execution results and feedback from the verifier.

### How I split the model across the GPUs

Kaggle provided four [NVIDIA L4s](https://www.nvidia.com/en-au/data-center/l4/) with 24 GB of memory each. The L4s don't have NVLink, so communication between GPUs was relatively expensive.

I initially tried tensor parallelism across all four GPUs (TP4). This splits individual layers across the GPUs and requires them to communicate repeatedly during inference.

When I profiled a 1,024-token chunk of input, roughly **159 of the 335 milliseconds** were spent on communication alone.

I benchmarked the connections between the GPUs and found that the Kaggle machine was running at PCIe Gen3 speeds.

| Communication benchmark | Measured aggregate bandwidth |
|---|---:|
| All four GPUs communicating together | 10.1 GB/s |
| Two independent pairs of GPUs | 19.8 GB/s |

I also tried forcing direct GPU-to-GPU transfers and tuning NCCL. Neither helped on this machine.

I ended up splitting the model into two pipeline stages, with 24 layers each. Each stage used two GPUs with tensor parallelism and distributed the experts between them.

This meant most of the frequent communication happened within each pair. The two pairs only needed to exchange intermediate results at the pipeline boundary.

![TP4 split every layer across four GPUs. In TP2 + PP2 each pair handled 24 layers. The pairs moved 19.8 GB/s combined, compared with 10.1 GB/s for the four-GPU ring.](figures/gpu-parallelism.png)

I patched vLLM to support this configuration for Flash-Next, including how it distributed the embedding tables, output layer and attention cache across the pipeline stages.

| Configuration | Concurrent sessions | Tokens/s |
|---|---:|---:|
| TP4 | 7 | 182 |
| TP2 + PP2 | 7 | 157 |
| TP2 + PP2 | 12 | 227 |

TP4 was actually faster with seven sessions. The advantage of pipeline parallelism was that I could fit more long conversations in memory and get higher overall throughput.

### Making room for more conversations

Every conversation needs memory for its KV cache, which lets the model reuse computations from previous tokens.

This becomes particularly expensive with a coding agent. A single puzzle could go through dozens of model calls, with the conversation growing after each one.

Flash-Next also uses a combination of sparse attention and recurrent layers. I needed to manage both types of state for a conversation to resume efficiently.

I made several changes to reduce memory usage.

| Change | What I did |
|---|---|
| 4-bit KV cache | Implemented software NVFP4 storage for the sparse attention cache on L4s, keeping the attention indexer in FP8. |
| Recurrent state | Packed smaller convolution states into unused space in the existing recurrent cache blocks. |
| 8-bit dense layers | Quantized several attention projections, recurrent layer projections and the output head to INT8. |
| CPU embeddings | Moved the input embedding table to CPU memory. |

The L4 doesn't have native FP4 execution support, so I wrote kernels to unpack the attention cache when needed. During decoding, only the selected attention rows had to be unpacked.

I also added instrumentation to measure how much cache each request actually consumed and checks to verify the quantized weights during loading.

The last three changes together increased the available cache from **301 to 387 blocks**, roughly 29% more capacity.

### Saving too much cache

One of the more surprising results came from trying to improve prefix caching.

Every time the model called Bash, it would finish generating a response, wait for the command to run and then send the conversation back with the new output appended.

Ideally, the server would only need to process the newly added tokens.

I initially tried saving the recurrent state at every cache block boundary so the model could resume from more points in the conversation.

This completely broke cache reuse.

With 16 long conversations, the server needed roughly 550 cached blocks and only had 301 available. It kept evicting the very states that the next model calls needed.

I reproduced this on CPU using vLLM's scheduler, which made it much easier to test different caching policies without spending GPU quota.

I eventually kept the most recent checkpoint reached during generation and allowed older ones to be evicted.

| Cache policy | Prefix reuse | New input tokens processed per output token | Tokens/s |
|---|---:|---:|---:|
| Save every boundary | 0% | 23.9 | 163 |
| Sparse checkpoints with the latest generated state | 92% | 1.22 | 253 |

Both runs used 16 concurrent sessions.

This was enough to reach my initial throughput target for the 64K configuration.

### How many experts did I actually need?

Flash-Next is a mixture-of-experts model with 512 routed experts per layer. Only a small subset of them is activated for each token.

I wanted to see how many of those experts were actually being used when solving ARC puzzles.

I collected routing statistics separately for input tokens and generated tokens. Some experts were selected much more frequently than others, and the distribution varied across layers.

I experimented with keeping 448, 416 and 384 experts per layer, using different ways of estimating their importance.

For the final configuration, I kept 384 experts per layer using a combination of the input and generation routing statistics.

| | Routing decisions covered by the retained experts |
|---|---:|
| Input tokens | 97.30% |
| Generated tokens | 97.74% |

I could remove **25% of the experts** while retaining over 97% of the routing decisions observed in my calibration data.

This saved roughly 14.6 GB across the four GPUs.

I still needed to check how much accuracy I was losing. An expert that's rarely selected could still be important for a particular puzzle.

### Trying three-bit weights

I also experimented with reducing the expert weights further.

I wrote a custom CUDA kernel that used three bits for the gate and up projections of the experts, while keeping the down projection at four bits.

This freed up enough memory to run considerably more conversations simultaneously.

Both of these public evaluation runs used a 64K generation limit and generated roughly 5.6 million tokens.

| Configuration | Experts per layer | Sessions | Tokens/s | Correct grids |
|---|---:|---:|---:|---:|
| 4-bit | 512 | 20 | 322 | 93/172 |
| Mixed 3-bit and 4-bit | 384 | 40 | 430 | 85/172 |

The faster configuration solved eight fewer grids.

I ran each configuration twice on all 120 public puzzles, keeping concurrency fixed at 24 sessions.

| Configuration | Average correct grids |
|---|---:|
| 4-bit, 512 experts | 118/172 |
| 4-bit, 384 experts | 115.5/172 |
| Mixed 3-bit and 4-bit, 384 experts | 106/172 |

After seeing the drop in accuracy in the three-bit runs, I decided to keep 384 experts per layer and go back to four-bit weights for the final submission.

### Keeping both pipeline stages busy

With two pipeline stages, the GPUs could spend a surprising amount of time waiting for each other.

For example, with 20 active requests, the scheduler could end up alternating between batches of 12 and 8. The stage processing the smaller batch would finish early and wait for the other stage.

I modified the scheduler to distribute active requests more evenly between the two stages, aiming for batches of 10 and 10 in this case.

I also experimented with different batch sizes, input processing chunk sizes and numbers of concurrent conversations.

In one of the shorter replay benchmarks, I got the following results.

| Concurrent sessions | Tokens/s |
|---|---:|
| 48 | 548 |
| 64 | 610 |
| 80 | 649 |

The problem was that these benchmarks had relatively short conversation histories. During a full run, some puzzles would grow to over 150,000 tokens.

Running 80 conversations at that length was a very different problem.

### Resuming after a tool call

The cache was organized into blocks of 5,568 tokens. If a response ended 4,000 tokens into a block, the server could have to process those 4,000 tokens again when the model returned from a tool call.

I patched vLLM to save the recurrent state at the exact position where processing stopped. When the model returned, the server checked that the previous tokens matched and resumed from the saved state if it was still available.

I also limited how much memory these checkpoints could occupy and released them when a puzzle finished.

In a stress test with 48 concurrent conversations, **all 123 follow-up calls resumed from the exact saved position**.

In a separate benchmark with the same concurrency, this reduced recomputation by **48%** and improved throughput by **5%**.

### What happened when the conversations got longer?

One of my longer runs started at around 600 tokens per second and eventually dropped to around 130.

Prefix reuse had fallen from roughly 90% to 20%, even though vLLM reported zero preemptions.

The conversations had grown beyond what the GPU cache could hold. While one puzzle was executing Python, another puzzle could take over its cached memory. When the first puzzle returned, the server had to process its conversation again.

I experimented with moving cached states to CPU memory and restoring them when needed.

I also patched the offloading integration so that the server could still use the exact end-of-response checkpoints when they were available on the GPU.

![While Python runs for puzzle A, puzzle B can replace its GPU cache. A copy in CPU memory lets the server restore the saved blocks and skip rereading most of the conversation.](figures/gpu-cache-offload.png)

In a 22-minute replay with 48 sessions and a deliberately constrained GPU cache, I got the following results.

| | GPU cache only | With CPU offloading |
|---|---:|---:|
| Generation speed | 186 tokens/s | 246 tokens/s |
| Prefix reuse towards the end | 0.2% | 85 to 88% |
| Server preemptions | 45 | 24 |

That was a **32% improvement in throughput**.

Offloading helped with conversations waiting between model calls. I still needed enough GPU memory for all the conversations actively generating tokens.

I added a memory controller to the harness that estimated how much cache each running puzzle would need. It stopped admitting new puzzles when memory was getting tight and temporarily paused some of the newer puzzles if the existing conversations grew too large.

### Speculative decoding

I experimented with DFlash2, a smaller model that drafted three tokens at a time for Flash-Next to verify together.

Looking at 19.3 million tokens generated by the harness, I found only around 22,800 distinct tokens. I reduced the drafter's vocabulary to roughly 33,000 tokens while keeping Flash-Next's full vocabulary.

| Benchmark | No drafter | Full vocabulary | Reduced vocabulary |
|---|---:|---:|---:|
| Short conversations | 350 | 385 | 517 |
| Long conversations | 415 | 450 | 420 |

Throughput in tokens per second on two L40S GPUs.

The reduced vocabulary helped considerably with shorter conversations, but the gains disappeared as the conversation histories grew longer.

On four L4s, the additional memory required by the drafter reduced the number of concurrent conversations from 48 to around 31. Individual conversations ran faster, but overall throughput dropped from 474 to 454 tokens per second.

I ended up leaving speculative decoding out of the final submission.

### GPU memory limits

I also tried more aggressive GPU memory utilization. At 97%, the server could start successfully and still run out of memory on its first request because some buffers were allocated lazily. I settled on 96% and added a startup test with a 250,000-token input.

### Final configuration

| Setting | Value |
|---|---|
| GPUs | 4 L4s, 24 GB each |
| Inference engine | vLLM 0.32.0 |
| Parallelism | TP2, PP2 and expert parallelism |
| Experts per layer | 384 of 512 |
| Expert weights | 4-bit |
| Selected dense weights | 8-bit |
| Sparse attention KV cache | NVFP4 |
| Concurrent conversations | Up to 48, depending on available cache memory |
| Maximum context length | 262,144 tokens |
| Maximum generation per attempt | 196,608 tokens |
| CPU cache offloading | Up to 48 GiB |

In a six-hour evaluation on the public puzzles, the solver generated roughly **10 million tokens**, averaging **492 tokens per second** across all four L4s during solving.

![The replays reached 182, 227 and 253 tokens per second. The 64K public runs reached 322 and 430. The six-hour run averaged about 492 near the end. Workloads and settings differed.](figures/gpu-throughput.png)

The solver started 36 retries, got **122 of 172 grids right** and solved **81 of 120 puzzles completely**. With each puzzle weighted equally, the final score was **71.53%**.

The earlier three-bit configuration with CPU offloading had solved 103 grids. I changed both the model precision and the retry strategy between these runs, so I couldn't attribute the entire improvement to either one.

## Why the best score didn't count

I submitted the four-bit version before the deadline. The [L4 queue](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/747515) was backed up, and the run was still pending when [final selection closed](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/751292#3546896). I couldn't select it for the leaderboard.

On the [final leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/leaderboard?teamId=16617639), 37th scored 69.58 and 38th scored 68.89. My 69.31 would have placed **38th** if every other score had stayed the same.

## What I'd do differently

### Fine-tune the drafter

I wanted to fine-tune the speculative drafter on conversations generated by my own harness, but ran out of time.

A lot of the generated text followed similar patterns, particularly when writing Python, inspecting grids and calling tools. I already had millions of tokens of these conversations available.

Going through other solutions after the competition, quite a few people had success training their drafters on their own agent conversations. I'd have liked to try this alongside reducing the drafter's memory usage.

### Training after pruning and quantization

This is probably the experiment I most regret missing.

I spent a lot of time figuring out which experts to remove and how aggressively I could quantize the model. I never tried training the model again after compressing it.

One of the more interesting things I learned from other solutions was how much of the lost performance could be recovered through quantization-aware training and distillation. The original model could be used as a teacher to help the compressed model recover its reasoning and coding abilities.

I'd have particularly liked to try this with the three-bit configuration. Recovering some of the lost accuracy could have made the additional throughput worthwhile.

### Comparing independent solutions

My harness collected multiple programs and ranked them by how well they solved the examples. Once two programs passed every example, it had very little information to distinguish between them.

Another idea I liked from the other solutions was having a separate agent inspect both programs, execute them and reason about the differences between their interpretations.

I'd have liked to experiment with this, especially on puzzles where two programs passed every example but produced different test outputs.
