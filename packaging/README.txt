GlowJob (pl.vizcraft.glowjob)
=============================
AI relight · background · upscale

Everything runs on the phone: cut-out, depth, relighting, AI backgrounds (IC-Light) and upscaling.
{HW_NOTE}

Option A - from a Windows PC (fastest)
  1. On the phone: Settings > About phone > tap "Build number" 7 times,
     then Settings > Developer options > USB debugging: on.
  2. Connect the phone by USB, accept "Allow USB debugging?" on the phone.
  3. Double-click "Install on phone (USB).cmd". It installs the app, reads the
     phone's chip and copies only the models that phone uses (sizes above).

Option B - without a PC
  1. Copy this whole folder to the phone (USB file transfer, SD card, cloud...).
  2. On the phone open GlowJob.apk and install it (allow installing from that app if asked).
  3. Open GlowJob > Setup ("Setup needed" button) > Import models... and pick this folder.
     The import takes only the models for this phone's chip; you can delete the copied folder
     afterwards (the whole package is {SIZE}).

Using it
  Pick a photo, choose a mode (Mode tab), a look and light direction (Light tab), a scene for new
  backgrounds (Scene tab), then Preview or Process. Results are saved to Pictures/GlowJob.
  Hold the photo to compare with the original; tap it to zoom.

Licence
  GlowJob, Copyright 2026 Vizcraft.pl Jacek Jabłonowski. Licensed under the Apache License 2.0 (LICENSE.txt,
  NOTICE.txt); provided as is, without warranty. The AI models are not covered by it - see below.

Models and licences
  BiRefNet-lite (MIT), Depth Anything V2 Small (Apache-2.0), Real-ESRGAN x4plus (BSD-3-Clause),
  IC-Light weights (CreativeML OpenRAIL-M, code Apache-2.0) on Realistic Vision 5.1 (CreativeML OpenRAIL-M),
  sd-vae-ft-mse (MIT), CLIP text encoder. ONNX Runtime (MIT) with Qualcomm QNN runtime.
  The AI background models come with use restrictions that you accept by using them: see
  models\LICENSES\MODEL_NOTICES.txt (sources, changes, restrictions) and the full licence texts there.
