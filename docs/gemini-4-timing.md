# Gemini 4 Live Translate timing check (XY-407)

On 28 December 2026 we ran one turn in each direction from the DE–EN baseline
dialogue D01 at commit `0eb6a74`. We used `gemini_4_live_translate` with
`GEMINI_4_TAIL_S=3` and no audio degradation. The agent spoke German in turn 2
and the customer spoke English in turn 1.

## Live results (XY-416)

All values are in seconds. The four timestamps share the start of audio input
as their origin. The WAV columns show playback durations.

| Direction | source_start | source_end | first_target_audio | target_end | Input WAV | Output WAV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DE → EN | 0.0000 | 9.6257 | 1.6345 | 12.7445 | 9.6185 | 11.7500 |
| EN → DE | 0.0000 | 13.9211 | 3.2268 | 17.7400 | 13.9202 | 16.7500 |

The measured input end exceeded the recording duration by 7.2 ms and 0.9 ms
respectively. Both measurements excluded the three seconds of padding.
The output timestamps matched the arrival of the first and last chunks
classified as speech in the diagnostic log. Playback can include leading silence.

## Listening check (29 December 2026)

- DE → EN (`d1.t2.agent.wav`): A short hesitation follows “Yes”. The translation
  includes the requests for the customer's name, contract number and address.
- EN → DE (`d1.t1.client.wav`): The WAV opens with about two seconds of silence.
  The five-euro increase is correct. The final question asks what became more
  expensive, while the customer asked why the bill went up.

Both final sentences were audible in full. These observations cover two turns only.

## Automated checks (XY-415)

Run `uv run --locked python -m pytest -q tests/test_gemini_4.py` from `backend`.
All 15 tests passed. For a 150 ms recording the simulated sender dispatched
blocks at 100 and 150 ms. The default Gemini 3.5 schedule stayed at 0 and 100 ms.
Tests covered input with and without padding, a short final block, and quiet
output before and after speech.
