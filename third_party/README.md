# Third-party licenses and access

[Action-Bench](../LICENSE) and the [standalone EigenDExplore package](../packages/eigendexplore/LICENSE) use the MIT license. The table below records upstream notices for the research submodule, host integrations and hand recipes. Keep the notices with copies of the corresponding software. [Cluster setup](../docs/cluster-transfer.md) covers the separate installations and research inputs.

## Notices in this checkout

The [host lock](benchmarks.lock.yaml) pins the source revisions. The patches modify those sources during setup. Source notices remain in the patched installations. The [hand recipes](../src/action_bench/assets/) identify the upstream descriptions used to extract kinematics.

| Source | Local license and attribution |
| --- | --- |
| [DPPO at 14b0cf7](https://github.com/maxrudolph1/dppo/tree/14b0cf7295751e7fa3db206c53b71d336d63b92c) | [MIT](licenses/DPPO.txt), also included in the submodule |
| [IsaacGymEnvs](https://github.com/isaac-sim/IsaacGymEnvs/tree/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3) and SimToolReal's embedded IsaacGymEnvs | [BSD 3-Clause](licenses/IsaacGymEnvs.txt) |
| [SimToolReal](https://github.com/tylerlum/simtoolreal/tree/84058661e297576f0849a25782c6fc49d611338d) | [MIT](licenses/SimToolReal.txt) |
| rl_games 1.6.5 and SimToolReal's vendored rl_games | [MIT](licenses/rl_games.txt) |
| [Spider](https://github.com/facebookresearch/spider/tree/71238456bf97a7eeb3d0471aa31974e2d404d4ae) | [Upstream CC BY-NC notice](licenses/Spider.txt). The Spider patch modifies the runtime and optimizer integration and is distributed subject to those terms. |
| [DexMachina](https://github.com/MandiZhao/dexmachina/tree/adae5bf620c57723d185b2757ee3ce9656927c20) | [MIT](licenses/DexMachina.txt) |
| [Wuji description](https://github.com/wuji-technology/wuji-description/tree/1407beed7f478f6ba472d1c42bbdee6f4eec8f7f) | [MIT](licenses/Wuji.txt) |
| [Sharpa description](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/tree/6eea427eb24189519f32b9f21674cd534d3f973c) | [License header](licenses/Sharpa-LICENSE.txt), [NOTICE](licenses/Sharpa-NOTICE.txt), [Apache 2.0](licenses/Apache-2.0.txt). The recipe extracts joint and link data for retargeting. |
| Selected host asset notices | [KUKA iiwa](licenses/kukaiiwa.txt) and [YCB](licenses/ycb.txt) from the pinned host asset directories |

## Access on another cluster

Software notices do not grant access to gated downloads, data, robot assets or accounts. Check the terms supplied with your specific version and the destination cluster's access controls before copying private files.

- **DeXtreme** uses [NVIDIA Isaac Gym Preview 4](https://developer.nvidia.com/isaac-gym). Obtain the runtime through NVIDIA's archive under the applicable agreement. Keep the runtime and its accompanying licenses together outside Git. The BSD notice above applies to the environment code.
- **SimToolReal** uses [Isaac Sim](https://developer.nvidia.com/isaac/sim). Review NVIDIA's terms before the [installation step](../docs/simtoolreal.md) that sets the acceptance variable.
- **MANO** is needed to fit new keypoints. The [MANO terms](https://mano.is.tue.mpg.de/license.html) cover individual noncommercial use on computers controlled by the user or their organization. Verify that the destination and intended use qualify. Keep the registered download and model files private. See the [retargeting guide](../docs/retargeting.md).
- **EgoDemo** requires [dataset access and acceptance of the provider's terms](https://huggingface.co/datasets/LightwheelAI/EgoDemo). The 6 Hz study used dataset revision `4080bd9e51098ed306243e53f9d80872f698650c`. Check those terms before moving derived files. Authenticate locally when downloading.
- **Optional rendering** uses the external [ManipTrans hand assets](https://github.com/ManipTrans/ManipTrans/tree/a3d08cfe3c3a5868a7f057533bcaf759c5af4705). Follow the source terms for the URDF and meshes.

The [task-pack inventory](../taskpacks/README.md) and source manifests describe fixed benchmark inputs. The inventory of asset-specific permissions, including OakInk2 and individual meshes, is incomplete. Keep the provider's notices and confirm permission for the use and destination. Never commit credentials, private license keys, account tokens or vendor archives.
