# Third-party notices

## Flight model

The MJCF files adapt the [Gazebo Classic plane](https://github.com/PX4/PX4-SITL_gazebo-classic/tree/f835e077d06eaf09a57d5152fcfb85244b53b77a/models/plane), credited to Roman Bapst. The [package metadata](https://github.com/PX4/PX4-SITL_gazebo-classic/blob/f835e077d06eaf09a57d5152fcfb85244b53b77a/package.xml) lists BSD.

The eight OBJ files in `model/meshes` are conversions of COLLADA meshes available in the [PX4 RC Cessna model](https://github.com/PX4/PX4-gazebo-models/tree/46f42e7b39d300af2cbe395f1a4a8424a78e5a23/models/rc_cessna/meshes), credited to Benjamin Perseghetti. The source DAE files match the Classic plane files after line-ending normalization. Conversion applies the source units and SDF scaling. Copyright (c) 2022, PX4 Autopilot for Drones. All rights reserved. See the [BSD 3-Clause license](licenses/PX4-BSD-3-Clause.txt).

The Python/JAX dynamics adapt the following C++ implementations under the [Apache License 2.0](licenses/Apache-2.0.txt).

- [LiftDragPlugin](https://github.com/PX4/PX4-SITL_gazebo-classic/blob/f835e077/src/liftdrag_plugin/liftdrag_plugin.cpp) — Copyright (C) 2014-2016 Open Source Robotics Foundation.
- [GazeboMotorModel](https://github.com/PX4/PX4-SITL_gazebo-classic/blob/f835e077/src/gazebo_motor_model.cpp) — Copyright 2015 Fadri Furrer, Michael Burri, Mina Kamel, Janosch Nikolic and Markus Achtelik, ASL, ETH Zurich, Switzerland.

## Network

The [adapted U-Net](algorithms/sortieflow/meta_fm_unet/) is based on [Meta Flow Matching](https://github.com/facebookresearch/flow_matching/tree/11568d37f8d5a080e12aa7b5305d9c35ae07d136/examples/image/models). Copyright (c) Meta Platforms, Inc. and affiliates. [CC BY-NC 4.0](algorithms/sortieflow/meta_fm_unet/LICENSE) applies. Changes include continuous flight conditioning, package-relative imports and a nonpersistent frequency buffer.

The network also incorporates [OpenAI guided-diffusion](https://github.com/openai/guided-diffusion) under its [MIT license](licenses/guided-LICENSE).

The U-Net credits [CLIP](https://github.com/openai/CLIP) for attention pooling ([MIT](licenses/CLIP-LICENSE)) and [VDM](https://github.com/google-research/vdm/blob/main/model_vdm.py) for Fourier features (Copyright 2022 The VDM Authors, [Apache 2.0](licenses/Apache-2.0.txt)). Its attention block references a [TensorFlow implementation](https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/models/unet.py#L66) whose separate license has not been confirmed.
