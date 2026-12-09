# Run outputs not in this branch

The submission branch keeps every run's `meta.json` and scores, and the full per-item outputs of the runs behind the headline numbers: the base model and v5 Charlie on the test split (seeds 0, 1, 2), Charlie's eval-split run, and both models' MMLU test and AIReg-Bench runs.

To keep this branch under the competition's 100 MB limit, the per-item outputs of the other runs (earlier variants, rival models, teacher trials) are left out. They are listed here with their sizes and SHA-256 hashes. Their scores are in each run's summary file and in `EXPERIMENTS.md`.

| File | Size (MB) | SHA-256 |
|---|---|---|
| `AIReg-Bench/sft-v2-checkpoint-75-aireg/outputs.jsonl` | 9.01 | `bc7f5ad1742621f06eea9d36e06277eb4b7b4ec8efffee0ba85e161dc7cd6fd5` |
| `MMLU/sft-v4-checkpoint-180-mmlu/mmlu.json` | 4.60 | `cb699b68117ac89f4973b21c1453a3755f00098a6ee328b88b12c34b3e990d98` |
| `MMLU/sft-v6-checkpoint-260-mmlu/mmlu.json` | 4.60 | `575c83d875cd396e8ec431a182e452fece1fd1be821bb074707e2a703d1920e5` |
| `MMLU/sft-v6b-checkpoint-260-mmlu/mmlu.json` | 4.60 | `2acc0c034b8b0d033f8a45c04a9364c2d1c6bc85268d781796db8eb92bb4cfe1` |
| `MMLU/sft-v7-checkpoint-280-mmlu/mmlu.json` | 4.60 | `3c1d83ba069721bef8bce04543c54a1e316a65eccdebe603a10e2445dc8d9fa9` |
| `deepseek-V41-Flash-1017-detailed/outputs.jsonl` | 4.30 | `60d94be35e23f6629d9d246c97e3d1a35e5b262a2f5d050ac0745855ceb19bc1` |
| `deepseek-V41-Flash-1017-eval/outputs.jsonl` | 4.52 | `b8a243c36ee1406f232f0578f8a8590cd159b73005baf229a895f246d400f406` |
| `deepseek-V41-Flash-1017/outputs.jsonl` | 4.35 | `a83f34de659880dda70fe454ff07d1f1b87d37575a6e9a5c47d7698cf2c3a04b` |
| `glm-5.3-flash/outputs.jsonl` | 1.77 | `624e1b412ef3d33be7d7d80ddc1756fe438bcf732d0b932f83fcbf0632afba8a` |
| `gpt-oss-120b/outputs.jsonl` | 1.46 | `03ac4c8088b90b5a637764506fa94b0c70f6980ad316adf17e94fd207de44554` |
| `gpt-oss-20b-recount/outputs.jsonl` | 1.58 | `d4e4bc86c124eff4e2fd56e8242fe75ff1c7ec3d3f5eb126bfcda8dc222ec81f` |
| `gpt-oss-20b-t0.3-low/outputs.jsonl` | 1.88 | `367fa3476fb7f1742375010f1d8b3e6073477123af64cffe0bf398e596888806` |
| `gpt-oss-20b/outputs.jsonl` | 1.00 | `d85ffccc4872da61d1c5554a78845b4c8385644e545c8e1d8e74dce7612d3bdf` |
| `inkling-2-small/outputs.jsonl` | 1.92 | `a2c13e4c74144ea6ae78d52dd3808942cf5212dedd618751e29e4f1139435466` |
| `nemotron-3.5-lightning/outputs.jsonl` | 7.46 | `005a2cfe7ffe728f8723a358753615bc79464da6a0d01820c6eb799e36087840` |
| `qwen3.8-27b/outputs.jsonl` | 4.16 | `8c007e7e6ca8340935ae422ad4a69680b1f6a41a06ca31effee982977e9b206f` |
| `sft-v2-checkpoint-75-eval-r2-t0-low/outputs.jsonl` | 2.32 | `4058c4e3922230fb305cd2539a1a4dd733752ad0f74b52885f4e4e50f90efada` |
| `sft-v2-checkpoint-75-eval-r2-t0.1-low/outputs.jsonl` | 2.25 | `e6c24ebc9f0d3f1b9e347e11ac27d76560d43c686adc66adb36d2669f5c9860e` |
| `sft-v2-checkpoint-75-eval-r2-t0.2-low/outputs.jsonl` | 2.31 | `7f1080ddbfd2434e20d275a9d99d28154ecb846ed6cf3450c3acafb0f25991d9` |
| `sft-v2-checkpoint-75-eval-t0-high/outputs.jsonl` | 2.29 | `9507fe19257e8dc5a027210cd0aca5117ec9244ab2dccad01d8950d79be2f4e9` |
| `sft-v2-checkpoint-75-eval-t0-low/outputs.jsonl` | 2.31 | `9102383c106efe36cf212122462bb30ad493e5bd705cdf03902fcd438c370b39` |
| `sft-v2-checkpoint-75-eval-t0-medium/outputs.jsonl` | 2.29 | `7df29bcae1065a0aa666a9c947f0c827444a386824f515b9fb2690a64c35b396` |
| `sft-v2-checkpoint-75-eval-t0.3-high/outputs.jsonl` | 2.30 | `5aa4e08887f77c0d4fd236b85b35d9c256894aada68578a5f6ed795e9ca0ed91` |
| `sft-v2-checkpoint-75-eval-t0.3-low/outputs.jsonl` | 2.34 | `3c6a9dcff3084185a40098c6d06b628c845f86c6aa0bcf86bda2e29edd96834a` |
| `sft-v2-checkpoint-75-eval-t0.3-medium/outputs.jsonl` | 2.28 | `2a7186e9f8ea381b525c5fb75bb1544ff976c35ceb59eb31fd0480bea5438247` |
| `sft-v2-checkpoint-75-eval-t0.6-high/outputs.jsonl` | 2.33 | `f58f607dde06b4d536a9a85076e2cac9796a7f18e839d1e039f1b108f370dc1c` |
| `sft-v2-checkpoint-75-eval-t0.6-low/outputs.jsonl` | 2.31 | `e3723aebced23497b5ef8fc2ec2c7719fface0b842fd8443519d8c87869c54cf` |
| `sft-v2-checkpoint-75-eval-t0.6-medium/outputs.jsonl` | 2.31 | `74bfb0637998303c74aa4e265c753fe0fd45aa092128e3e64730da21939f30a7` |
| `sft-v2-checkpoint-75-eval-t1-high/outputs.jsonl` | 2.35 | `4668e4e2a77ad96c1dcb393d71372b50c6c76876ff940ba105924be1cda45ee7` |
| `sft-v2-checkpoint-75-eval-t1-low/outputs.jsonl` | 2.31 | `597fb79ca0b196bd49b6a5aa3fd68f2cf24612b0f69071a0d1339208eac16bcc` |
| `sft-v2-checkpoint-75-eval-t1-medium/outputs.jsonl` | 2.33 | `ee1fa210b723864f04a9a074c53c358fda781ed4aeb498b4c8ae634bac661604` |
| `sft-v2-checkpoint-75-recount/outputs.jsonl` | 2.25 | `3e7915170edff0a92c09f705d4a624352b94fc7832a4ba8b8dc056735070e01b` |
| `sft-v2-checkpoint-75-s0.25-eval/outputs.jsonl` | 6.82 | `765e3fa22488d827dacd316f4894302430a8a6b7203089ce7e30c6e32fd16dce` |
| `sft-v2-checkpoint-75-s0.5-eval/outputs.jsonl` | 3.03 | `736eb694565ebf48e29ffb0c1c26754b82046fc3225139dff1e83255c388f84d` |
| `sft-v2-checkpoint-75-s0.75-eval/outputs.jsonl` | 2.37 | `89f45b1a9c611c13320b342db1a3a52ba944c7f641da61c25543cde3c27f05be` |
| `sft-v2-checkpoint-75-t0.3-low/outputs.jsonl` | 2.22 | `cd9d3c095fe1bd8b558a13819d491f40ee1009680d375c03852cbfa0ef26abe3` |
| `sft-v2-checkpoint-75/outputs.jsonl` | 1.47 | `1483a668f381f214f79a60d0bd780c8444b43eef214c1c1b22b29886e5ebafc1` |
| `sft-v3-checkpoint-150-eval/outputs.jsonl` | 2.33 | `993dda5975d54feb80eccec5edf9bd28dc0c837813d57bdfc608c03fa7c58989` |
| `sft-v4-checkpoint-180-eval/outputs.jsonl` | 2.27 | `615ff08dfd8e08f318c43d5ac3684666b489f43ce1c51428c7ee494d2d5ed61d` |
| `sft-v4-checkpoint-180-s0.5-eval/outputs.jsonl` | 5.81 | `d0574c9a973ad8384eaba903f81f7c7b315103430b4f0ad65ec48398ace7a03b` |
| `sft-v4-checkpoint-180-s0.75-eval/outputs.jsonl` | 2.46 | `e16a70613a32e02d918128d7c8cf10612a7d7c4394ae67d9e737ecdcb5cd1960` |
| `sft-v4-checkpoint-180/outputs.jsonl` | 2.26 | `971487f9604dbf6a7432949a8f388a2f6dab35c42b2810d4a72944f61601f8ab` |
| `sft-v5a-checkpoint-620-eval/outputs.jsonl` | 2.44 | `c183e2a9485585109d3a6426e39857d92a9f0b37745db55fcfbb3914e6ca215d` |
| `sft-v5b-checkpoint-380-eval/outputs.jsonl` | 2.34 | `b8fb0553627030e44c7ffa89014bae53693ecff59591381dc112848fef7f6425` |
| `sft-v5c-checkpoint-180-eval/outputs.jsonl` | 2.35 | `aeb906fcab8b9efb52b023ee6717edfc17904b3af91410c8cf98034dd06c2d49` |
| `sft-v5c-checkpoint-240-eval/outputs.jsonl` | 2.37 | `f9d38db42a692507128e2d1d97c1e16980a3f13e1d9c645e3056a83edbdbcf4a` |
| `sft-v5c-checkpoint-300/outputs.jsonl` | 2.26 | `297e7e1482c3f8cdf1b31accdb1dc90cd62dce8ba4f71d57ea26cd89771b8963` |
| `sft-v6-checkpoint-260-eval/outputs.jsonl` | 2.21 | `130c87c4f5d9f7ca4442564cd69e074e4ca664fbf48e8a8d6768f6f050b98ab4` |
| `sft-v6-checkpoint-260/outputs.jsonl` | 2.23 | `089e860548c95bb0c5a4ac4a7f5a85b272fb0d97fc3b0dd01e9ec6b164e2696e` |
| `sft-v6-checkpoint-300-eval/outputs.jsonl` | 2.35 | `0b9c37d25878c9c56e051dda3853dace7d7c429126273ec3cc23ad5132716349` |
| `sft-v6-checkpoint-320-eval/outputs.jsonl` | 2.33 | `fa7494128a7725d8f73d0b15e2f2a3173cb2b4d252091e2042c980806be51874` |
| `sft-v6b-checkpoint-260-eval/outputs.jsonl` | 2.47 | `ea1248faf824428f64e8786f448019752ecc52675750515d3002ecc99d013b5b` |
| `sft-v6b-checkpoint-260/outputs.jsonl` | 2.28 | `a7182e991a78974c3f6424f4015216a9bdb58a248985ab6ff8bac5974afa48fe` |
| `sft-v7-checkpoint-280-eval/outputs.jsonl` | 2.51 | `c48378d8e634779edc0af562abd3e4fc8e83df235a93cdae95b24250b4c01145` |
| `sft-v7-checkpoint-280/outputs.jsonl` | 2.46 | `c2f676889485bf7c986377096e1e41ec8a170551c4e9ae4913f51129de9830e8` |
