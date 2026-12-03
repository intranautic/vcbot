# bugs

```
Traceback (most recent call last):
  File "/home/folly/.virtualenvs/vcbot/lib/python3.14/site-packages/vcbot/transcription.py", line 907, in finish
    await asyncio.shield(self._finish_task)
  File "/home/folly/.virtualenvs/vcbot/lib/python3.14/site-packages/vcbot/transcription.py", line 915, in _finish
    await self.worker
  File "/home/folly/.virtualenvs/vcbot/lib/python3.14/site-packages/vcbot/transcription.py", line 743, in _write_transcripts
    start = max(0.0, chunk.captured_at - self.started_at)
                     ~~~~~~~~~~~~~~~~~~^~~~~~~~~~~~~~~~~
TypeError: unsupported operand type(s) for -: 'NoneType' and 'float'
```

```
[transformers] Passing `generation_config` together with generation-related arguments=({'begin_suppress_tokens', 'suppress_tokens'}) is deprecated and will be removed in future versions. Please pass either a `generation_config` object OR all generation parameters explicitly, but not both.
MIOpen: Warning [ParseAndLoadDb] File is unreadable: "/opt/rocm/share/miopen/db/gfx1152_4.HIP.fdb.txt"
[transformers] Ignoring clean_up_tokenization_spaces=True for BPE tokenizer WhisperTokenizer. The clean_up_tokenization post-processing step is designed for WordPiece tokenizers and is destructive for BPE (it strips spaces before punctuation). Set clean_up_tokenization_spaces=False to suppress this warning, or set clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output=True to force cleanup anyway.
```

## only during TUI mode
```
│while loading with AutoModelForCTC, an error is thrown:                                            ▃▃│
│Traceback (most recent call last):                                                                   │
│  File                                                                                             ▁▁│
│"/home/folly/.virtualenvs/vcbot/lib/python3.14/site-packages/transformers/pipelines/base.py", line   │
│246, in load_model                                                                                   │
│    model = model_class.from_pretrained(model, **kwargs)                                             │
│  File                                                                                               │
│"/home/folly/.virtualenvs/vcbot/lib/python3.14/site-packages/transformers/models/auto/auto_factory.  │
│py", line 409, in from_pretrained                                                                    │
│    raise ValueError(                                                                                │
│    ...<2 lines>...                                                                                  │
│    )                                                                                                │
│ValueError: Unrecognized configuration class <class                                                  │
│'transformers.models.whisper.configuration_whisper.WhisperConfig'> for this kind of AutoModel:       │
│AutoModelForCTC.                                                                                     │
│Model type should be one of Data2VecAudioConfig, GraniteSpeech5CTCConfig, HubertConfig,              │
│LasrCTCConfig, OmniASRCTCConfig, ParakeetCTCConfig, SEWConfig, SEWDConfig, UniSpeechConfig,          │
│UniSpeechSatConfig, Wav2Vec2Config, Wav2Vec2BertConfig, Wav2Vec2ConformerConfig, WavLMConfig.        │
│                                                                                                     │
│During handling of the above exception, another exception occurred:                                  │
│                                                                                                     │
│Traceback (most recent call last):                                                                   │
│  File                                                                                               │
│"/home/folly/.virtualenvs/vcbot/lib/python3.14/site-packages/transformers/pipelines/base.py", line   │
│262, in load_model                                                                                   │
│    model = model_class.from_pretrained(model, **fp32_kwargs)                                        │
│  File                                                                                               │
│"/home/folly/.virtualenvs/vcbot/lib/python3.14/site-packages/transformers/models/auto/auto_factory.  │
│py", line 409, in from_pretrained                                                                    │
│    raise ValueError(
```
