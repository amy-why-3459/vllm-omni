# Timed streaming audio samples

Each folder contains the first request in the ordered English manifest, “Get the trust fund to the bank early.” The complete WAV is the saved utterance scored in the timed run. Each chunk WAV contains the actual PCM slice of one streaming packet with a regenerated header. The record lists the request ID, reference, server revision, arrival times and PCM hashes.

| Service revision | Full utterance | Packet boundaries and reference |
|---|---|---|
| PR-free baseline | [WAV](before/utterance.wav) | [Record](before/record.json) |
| Previous five-step PR head | [WAV](after/utterance.wav) | [Record](after/record.json) |
| FP16 reference encoders | [WAV](f01/utterance.wav) | [Record](f01/record.json) |
| CFM final packet graph width | [WAV](f03/utterance.wav) | [Record](f03/record.json) |
| Sixteen reference setups per vocoder | [WAV](f04/utterance.wav) | [Record](f04/record.json) |
| Eight-row CFM microbatches | [WAV](f05/utterance.wav) | [Record](f05/record.json) |
| Packed Conformer attention | [WAV](f10/utterance.wav) | [Record](f10/record.json) |
| Singleton reference encoding | [WAV](f14/utterance.wav) | [Record](f14/record.json) |
| Wider Conformer continuation graphs | [WAV](f15/utterance.wav) | [Record](f15/record.json) |
| Fifty-frame acoustic reference window | [WAV](f16/utterance.wav) | [Record](f16/record.json) |
| Fifty mel frames of generated attention history | [WAV](f17/utterance.wav) | [Record](f17/record.json) |
