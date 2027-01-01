# Exact timing and Chinese prompt preflight

The source checkout supplies three separate commands. With the package installed,
run `magi2-lint configs/public/zh_teahouse_rain_540p5.json`. The linter uses the
local Qwen tokenizer from `--tokenizer-dir` or the staged rank-zero folder when
available. Otherwise it counts Han characters and word groups. It reports its
method, accepts the same prompt with different seeds and never changes the prompt.
A structural pass makes no prediction about the rendered scene.

For two complete 12.5 fps, 189-frame, 44.1 kHz stereo sources with matching
dimensions, use `magi2-join join --left A --right B --out movie --fade-ms 20`.
Both directories need raw `output.rgb.npy`, raw `output.pcm.npy` and a timebase
from `request.json` or `stage_c.json`. Save the printed pin separately. Run
`magi2-join verify --left A --right B --out movie --pin "$PIN"` to independently
repeat the join checks against both lossless sources and both MP4s.

* A contributes 188 frames, B contributes 187. The cut is at 15.04 s. Output
  contains 375 native frames, 750 duplicated 25p frames and 1,323,000 stereo
  sample pairs. Video cuts straight between frames. Optional 10–40 ms audio
  crossfade uses the outgoing handle without deleting any samples.
* Inspect the three-second EBU R128 short-term readings either side of the cut.
  A change above 1.5 LU or an unmeasurable window flags a listening check.
  Both MP4s pass decoded RGB, AAC loudness, true-peak and packet cadence checks.
* Separately, `magi2-join preview RUN` checks the 377-frame, 30.16 s portrait
  or landscape 540p single-pass Draft contract. It cannot be submitted to the strict join
  as a replacement for either segment.

## 中文工作流

在四个节点使用相同的公开 JSON。先检查分词和时间安排，再用干跑核对参数。
正式运行时去掉 `--dry-run`，保留独立输出目录、权重清单参数和 `--loudnorm`。
示例保持 12.5 fps，可修改种子生成多个独立候选。

```sh
python -B -S -m magi2_gb10.runtime.prompt_craft_linter configs/public/zh_teahouse_rain_540p5.json
python -B -S -m magi2_gb10.runtime.unified_resident --config configs/public/zh_teahouse_rain_540p5.json --run-dir teahouse --profile v1.4 --preset draft --loudnorm --dry-run
```

双段拼接交付保留 375 帧，原生时间线恰好 30 秒。377 帧单遍草稿会多出 0.16 秒。
剪辑前请用实速检查硬切点和声音衔接。

The preview check requires four ordered, successful Draft rank results with
finite full generation and zero swap-out, at least 1,330,056 stereo sample
pairs in raw PCM and exactly that count in the aligned prefix. The final
frame must last one frame period. Keep all four results and the native MP4.

For an independent Chinese scene try [Lantern Alley](../configs/public/zh_lantern_alley_540p5.json).
`magi2-lint --jobs queue.json` also reads `{"id":"scene","config":"scene.json"}`
entries relative to the queue. Each time span needs action text on the same line.
The default duration is five seconds.
