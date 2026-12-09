# NIDAR survivor detector (YOLO) – manikin test report

2026-12-08 · PDF version: [yolo_manikin_test_report.pdf](yolo_manikin_test_report.pdf)

## Summary

The team model detects human-like mannequins well, including from a head alone. It is unreliable on rescue/CPR dummies, lying dummies and detached limbs. On 32 manikin-only photos it detected **21/32** with the part-based rule now used in flight, against 17/32 with the old whole-body-only rule.

- **Strong:** store mannequins, dressed mannequins, CPR and baby manikins, training heads. Most were found with head + torso + limb + body together (evidence 0.93-1.00).
- **Weak:** legs only (1/4), torso only (2/5) and rescue dummies that look less human.
- **Main risk:** a rescue dummy lying on a stretcher (image 010) got **no detection at all**, even at a higher resolution or rotated. That is the closest case to a survivor lying on the floor.
- **False alarms:** 1 in 32 empty-room scenes, a tiny box far away that the in-flight size check removes.

The decisive test is still missing: the actual competition manikins, photographed from the drone's height.

## What was tested

| Item | Setting |
| --- | --- |
| Model | `NIDAR_survivor_FINAL_stageB.pt`, YOLO26s-seg, classes `whole_body`, `head`, `torso`, `limb` |
| Inference | image size 640, confidence 0.25, laptop CPU (no GPU), 147 ms per image median |
| Test set A (main) | 32 manikin-only photos from Wikimedia Commons: 18 full body, 5 head only, 4 legs only, 5 torso only |
| Test set B (earlier) | 19 manikin photos, each also cut into top / middle / bottom / left / right crops (114 views) |
| Negatives | 32 scenes with no people: office chairs, coat racks, clothes rails, boxes, classrooms, cubicles, stacked chairs |

Photos that also showed real people (CPR classes, soldiers carrying dummies) were left out, so a detection can only come from the manikin.

**Detection rule (same as in flight).** Boxes of one frame are grouped into persons. A part box at least 60 % inside a `whole_body` box belongs to it, and touching loose parts belong together.

- **Minimum score per class:** `whole_body`, `head` and `torso` 0.45; `limb` 0.50.
- **Evidence:** 1 - product of (1 - best score per class). For example, head 0.5 + torso 0.5 gives 0.75.
- **Limbs only:** evidence x 0.8, because chair and table legs look like limbs.
- **Counted frame:** evidence at least 0.5. In flight, a survivor is confirmed after 3 counted frames at the same map position.

"Old rule" below means the previous setting: a `whole_body` box of at least 0.5, other classes ignored.

## Results by view type

![Manikins detected by view type, old rule vs part rule](img/yolo_manikin_by_view.png)

*Test set A: 32 manikin-only photos (Wikimedia Commons), team model at 640 px, laptop CPU, 2026-12-08.*

The part rule gains most on full-body manikins, where the body box alone is often below 0.5 but head, torso and limb boxes are strong.

**Test set B (crops).** On 19 other manikin photos and their 95 crops, the part rule counted 74/114 views against 54/114 with the old rule. Full photos went from 9/19 to 13/19.

**False alarms.** On the 32 empty-room scenes, single frames counted:

- **Part rule:** 1/32. A 39 px "whole_body" 0.67 far away in an office photo; the in-flight size check removes it (under 0.25 m tall at any reachable range).
- **Without the limb-only discount:** 2/32. The extra one is an office-chair base scored `limb` 0.59, which is why limb-only candidates are scaled by 0.8.
- **Looser minimums (0.40 for all classes):** 3/32, adding a coat rack. Not used.

## Per-image results

Click an image number to open that photo with the model's boxes drawn on it; Source links to the original on Wikimedia Commons. Scores are the best box of each class in the photo (confidence 0.25 and up; "-" = no box). Evidence is the best grouped person, and 0.5 or more counts as detected. Boxes below their class minimum add no evidence, so a photo can show a score and evidence 0.00.

| Image | View | What it shows | Result | Evidence | whole_body | head | torso | limb | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [004](img/manikin_test/004_full_body_DETECTED.jpg) | Full body | CPR manikins in T-shirts (group) | Detected | 0.80 | 0.80 | 0.37 | - | - | [Commons](https://commons.wikimedia.org/wiki/File:Resusci_Anne_-_First_aid_training_dummies.jpg) |
| [008](img/manikin_test/008_full_body_MISSED.jpg) | Full body | Water-rescue dummy in wetsuit | **Missed** | 0.00 | 0.27 | - | - | - | [Commons](https://commons.wikimedia.org/wiki/File:Lifeguards%27_practice_mannequin_at_Bigbury.jpg) |
| [009](img/manikin_test/009_full_body_DETECTED.jpg) | Full body | Lifesaving dummy sitting on a deck | Detected | 1.00 | 0.60 | 0.81 | 0.84 | 0.86 | [Commons](https://commons.wikimedia.org/wiki/File:Lifesaving_dummy_at_Chesapeake_Beach_Water_Park_(50865282067).png) |
| [010](img/manikin_test/010_full_body_MISSED.jpg) | Full body | Rescue dummy lying on stretcher, outdoors | **Missed** | 0.00 | - | - | - | - | [Commons](https://commons.wikimedia.org/wiki/File:Rescue_dummy_downtown_Montpelier_VT_July_2023.jpg) |
| [011](img/manikin_test/011_full_body_DETECTED.jpg) | Full body | Sea-rescue dummy standing beside a chair | Detected | 0.94 | 0.45 | 0.45 | 0.80 | 0.73 | [Commons](https://commons.wikimedia.org/wiki/File:Sea_Rescue_Dummy_(54699804735).jpg) |
| [013](img/manikin_test/013_full_body_MISSED.jpg) | Full body | CPR manikin heads in carry bag | **Missed** | 0.497 | - | 0.497 | - | - | [Commons](https://commons.wikimedia.org/wiki/File:Laerdal_Little_Family_QCPR_training_manikins_in_carrying_bag,_Bosnia_and_Herzegovina_(2026)-bs.jpg) |
| [021](img/manikin_test/021_full_body_DETECTED.jpg) | Full body | Crash dummy seated, holding a sign | Detected | 0.95 | 0.60 | 0.55 | 0.29 | 0.70 | [Commons](https://commons.wikimedia.org/wiki/File:Crash_test_dummy_of_Toyota_16_October_2003.jpg) |
| [023](img/manikin_test/023_full_body_MISSED.jpg) | Full body | Crash dummy, exposed mechanics | **Missed** | 0.00 | 0.26 | - | - | - | [Commons](https://commons.wikimedia.org/wiki/File:Female_Crash_Test_Dummy_-_THOR_5th.jpg) |
| [024](img/manikin_test/024_full_body_DETECTED.jpg) | Full body | Crash dummy in car seat | Detected | 0.80 | 0.45 | - | - | 0.64 | [Commons](https://commons.wikimedia.org/wiki/File:IIHS_crash_test_dummy_in_Hyundai_Tucson.jpg) |
| [025](img/manikin_test/025_full_body_DETECTED.jpg) | Full body | Dressed mannequin outdoors | Detected | 0.93 | 0.53 | 0.34 | 0.45 | 0.73 | [Commons](https://commons.wikimedia.org/wiki/File:Christmas_Mannequin_Alteration_Store,_Miami_FL.jpg) |
| [027](img/manikin_test/027_full_body_DETECTED.jpg) | Full body | Shop mannequins in a store | Detected | 1.00 | 0.54 | 0.82 | 0.80 | 0.86 | [Commons](https://commons.wikimedia.org/wiki/File:Holt_Renfrew_Mannequins.jpg) |
| [028](img/manikin_test/028_full_body_DETECTED.jpg) | Full body | White shop mannequins | Detected | 0.99 | 0.46 | 0.74 | 0.82 | 0.75 | [Commons](https://commons.wikimedia.org/wiki/File:Mannequins_Unclad,_Closed_Store_Downtown_Miami_FL.jpg) |
| [029](img/manikin_test/029_full_body_DETECTED.jpg) | Full body | Three suited mannequins on plinths | Detected | 1.00 | 0.60 | 0.90 | 0.86 | 0.85 | [Commons](https://commons.wikimedia.org/wiki/File:Mannequins_in_Galeries_de_la_Capitale_3.jpg) |
| [051](img/manikin_test/051_full_body_DETECTED.jpg) | Full body | Baby CPR manikin lying | Detected | 1.00 | 0.62 | 0.94 | 0.90 | 0.86 | [Commons](https://commons.wikimedia.org/wiki/File:Pediatric_CPR_training_mannequin_(infant)-bs.jpg) |
| [055](img/manikin_test/055_full_body_DETECTED.jpg) | Full body | Mannequin in military gear | Detected | 0.99 | 0.62 | 0.69 | 0.79 | 0.63 | [Commons](https://commons.wikimedia.org/wiki/File:2004072705d_hr_-_A_mannequin,_on_display_at_the_Future_Warrior_exhibit,_shows_off_the_upper_torso_of_the_2010_Future_Force_Warrior_uniform_system.jpg) |
| [065](img/manikin_test/065_full_body_DETECTED.jpg) | Full body | Mannequin in coat and knit hat | Detected | 1.00 | 0.65 | 0.87 | 0.79 | 0.79 | [Commons](https://commons.wikimedia.org/wiki/File:Balaclava_as_suggested_fashion_piece_for_winter_2018_-_modelled_by_ModelTanja.jpg) |
| [067](img/manikin_test/067_full_body_DETECTED.jpg) | Full body | Mannequins in shop window (old photo) | Detected | 0.98 | 0.51 | 0.65 | 0.73 | 0.68 | [Commons](https://commons.wikimedia.org/wiki/File:Mannequins_in_Display_Window_-_DPLA_-_cb3e760cb712f7b962a94b2b70d32aff.jpg) |
| [068](img/manikin_test/068_full_body_DETECTED.jpg) | Full body | Mannequins in shop window (old photo) | Detected | 1.00 | 0.54 | 0.76 | 0.85 | 0.84 | [Commons](https://commons.wikimedia.org/wiki/File:Mannequins_on_Display_in_Short_North_-_DPLA_-_0ffeb7f2e8075b85474b4df6564b0242.jpg) |
| [002](img/manikin_test/002_head_only_DETECTED.jpg) | Head only | CPR manikin face, close-up | Detected | 0.58 | 0.58 | - | - | - | [Commons](https://commons.wikimedia.org/wiki/File:Resusci_Anne.jpg) |
| [005](img/manikin_test/005_head_only_MISSED.jpg) | Head only | CPR manikin head, rubber face removed | **Missed** | 0.49 | 0.49 | - | - | - | [Commons](https://commons.wikimedia.org/wiki/File:Resusci_Anne_without_rubber_face.jpg) |
| [030](img/manikin_test/030_head_only_DETECTED.jpg) | Head only | Training head with hair | Detected | 0.94 | 0.78 | 0.72 | 0.39 | - | [Commons](https://commons.wikimedia.org/wiki/File:Hairdresser_training_head_(mannequin_head)_from_company_L%27Image,_No.1.jpg) |
| [031](img/manikin_test/031_head_only_DETECTED.jpg) | Head only | Training head, close-up | Detected | 0.93 | 0.70 | 0.75 | - | - | [Commons](https://commons.wikimedia.org/wiki/File:Hairdresser_training_head_(mannequin_head)_from_company_L%27Image,_No.2.jpg) |
| [035](img/manikin_test/035_head_only_DETECTED.jpg) | Head only | Training head on stand | Detected | 0.98 | 0.83 | 0.69 | 0.67 | - | [Commons](https://commons.wikimedia.org/wiki/File:Hairdresser_training_head_(mannequin_head)_from_company_L%27Image,_No.6.jpg) |
| [037](img/manikin_test/037_legs_only_MISSED.jpg) | Legs only | Detached legs on grass | **Missed** | 0.00 | - | - | - | - | [Commons](https://commons.wikimedia.org/wiki/File:Discarded_Mannequin_Legs,_Alley_Between_Halsted_Street_and_Emerald_Avenue,_Bridgeport,_Chicago,_IL_(54837905703).jpg) |
| [039](img/manikin_test/039_legs_only_MISSED.jpg) | Legs only | Display legs in socks | **Missed** | 0.00 | 0.35 | - | - | - | [Commons](https://commons.wikimedia.org/wiki/File:Leg_and_Ankle_Warmers,_Nishiki_Market,_Kyoto,_Japan_(239956081).jpg) |
| [040](img/manikin_test/040_legs_only_MISSED.jpg) | Legs only | Bent mannequin legs | **Missed** | 0.00 | 0.30 | - | - | 0.32 | [Commons](https://commons.wikimedia.org/wiki/File:Shop_window_in_Bielsko-Bia%C5%82a,_Poland_-_Socks_on_mannequin_legs_-_Fashion_in_2021.jpg) |
| [057](img/manikin_test/057_legs_only_DETECTED.jpg) | Legs only | Mannequin hips and legs in shorts | Detected | 0.90 | 0.60 | - | 0.39 | 0.77 | [Commons](https://commons.wikimedia.org/wiki/File:Female_%26_Male_Mannequin_Torsos_-_Greenwood_Louisiana_Flea_Market.jpg) |
| [003](img/manikin_test/003_torso_only_MISSED.jpg) | Torso only | CPR torso in carry case | **Missed** | 0.48 | 0.37 | 0.29 | 0.48 | - | [Commons](https://commons.wikimedia.org/wiki/File:Resusci_Anne_-_CPR_dummy.jpg) |
| [056](img/manikin_test/056_torso_only_MISSED.jpg) | Torso only | Dress form | **Missed** | 0.00 | - | - | - | - | [Commons](https://commons.wikimedia.org/wiki/File:Corrugated_fiberboard_cartons_and_female_mannequin_at_Hall_B,_World_Trade_Center_20240906.jpg) |
| [058](img/manikin_test/058_torso_only_DETECTED.jpg) | Torso only | Female mannequin torso with hat | Detected | 0.99 | 0.71 | 0.41 | 0.88 | 0.78 | [Commons](https://commons.wikimedia.org/wiki/File:Plates,_Collectibles,_and_Hatted_Female_Mannequin_Torso_-_Greenwood_Louisiana_Flea_Market.jpg) |
| [059](img/manikin_test/059_torso_only_DETECTED.jpg) | Torso only | Mannequin parts in a junk pile | Detected | 0.59 | - | - | - | 0.73 | [Commons](https://commons.wikimedia.org/wiki/File:Records,_Chair,_and_Male_Mannequin_Torso.jpg) |
| [060](img/manikin_test/060_torso_only_MISSED.jpg) | Torso only | Pile of mannequin torsos | **Missed** | 0.00 | - | - | - | - | [Commons](https://commons.wikimedia.org/wiki/File:Unemployed_mannequin_torsos,_Old_Bazaar,_Antalya,_Turkey.jpg) |

## Tested images

All 32 test photos with the model's output drawn on them: boxes and masks for `whole_body`, `head`, `torso` and `limb`. The caption under each photo gives its number from the table above, the view type, the result and the evidence score.

### Detected (21 of 32)

Green frame = counted as a survivor by the in-flight rule (evidence at least 0.5).

![Detected manikin test images, 21 of 32](img/yolo_manikin_detected.jpg)

### Missed (11 of 32)

Red frame = not counted. 003, 005 and 013 were just under the line (0.48-0.497); the others got no usable box at all.

![Missed manikin test images, 11 of 32](img/yolo_manikin_missed.jpg)

## Why manikins are missed

The misses come from manikins that look little like people, not from the threshold. Tuning won't fix them; only training images will.

| Miss | What the model did | Likely cause |
| --- | --- | --- |
| 010 rescue dummy lying on stretcher | No box at all | Lying pose, outdoor clutter, dummy unlike anything in training |
| 008 water-rescue dummy in wetsuit | `whole_body` 0.27 | Orange featureless head, upright full-length suit |
| 023 crash dummy with exposed mechanics | `whole_body` 0.26 | Metal frame and joints instead of a body shape |
| 037, 039, 040 legs only | No box, or under 0.35 | Legs without a body; socks or a bent pose |
| 056 dress form, 060 pile of torsos | No box | Headless, limbless shapes |
| 003 CPR torso in case, 005 CPR head without its face, 013 heads in bag | 0.48-0.497 | Just under the line; would count with a slightly lower minimum |

**Simple fixes tried on the misses** (010, 008, 023, 037, 039, 040):

- **Larger input (960 px):** only 040 recovered (0.59).
- **Image rotated 90°:** only 008 recovered (0.83). A lying dummy seen sideways is closer to what the model knows.
- **Test-time augmentation:** not supported by this model.
- **010 stayed at zero in every variant.**

Lowering the minimums to 0.40 would recover the near misses, but it also adds a coat rack and a chair as false alarms (see Results). It is not worth the trade.

## Recommendations

Test the real competition manikins first, then fine-tune only if they are missed.

1. **Collect 50-100 photos or a short video of the actual competition manikins.**
    - Shoot from the drone's view: about 1 m high, camera tilted 30° down.
    - Pose them sitting and lying on the floor, 0.7-4 m away.
    - Include partly hidden views: behind a wall, at the image edge, only the head or the legs.
    - Add 30+ photos of the empty arena (partitions, chairs, posts) as negatives.
2. **Run `scripts/eval_survivor_model.py <photos-or-video> --neg <empty-arena-photos>`.** It applies the in-flight rule and gives the share of frames counted and the false-alarm frames.
3. **Judge the result:**
    - At least ~30 % of manikin frames counted is enough. The detector runs at about 10 frames/s and needs 3 counted frames per survivor.
    - Under that, or any false-alarm frames on the empty arena, means fine-tuning is needed.
4. **If fine-tuning:**
    - Label those photos with the same 4 classes, including lying poses and part-only crops.
    - Mix them with the existing training data.
    - Re-export the TensorRT engine on the Orin (`scripts/setup_survivor_model.sh`).
5. **Keep the current thresholds** (0.45 / 0.45 / 0.45 / 0.50, limb-only x0.8) unless the step 2 results show a clear reason to change them.

## How to reproduce

| What | Where |
| --- | --- |
| Evaluation script (same rule as in flight) | `scripts/eval_survivor_model.py` |
| Detection rule (part grouping, thresholds, range cues) | `src/nidar_nav/nidar_nav/survivor_tracker.py` |
| Thresholds used in flight | `src/nidar_nav/config/nidar.yaml`, section `nidar_survivors` |
| Unit tests for the rule | `src/nidar_nav/test/test_survivor_parts.py` |
| Annotated test images (DETECTED / MISSED in the file name) | `docs/img/manikin_test/` |
| Image sources, authors and licences | `docs/img/manikin_test/sources.json` |

Example: `scripts/eval_survivor_model.py ~/manikin_photos --neg ~/empty_arena --out /tmp/eval`. It needs `ultralytics` and the model file in `~/nidar/models/`. Test images came from [Wikimedia Commons](https://commons.wikimedia.org); the annotated copies are in `docs/img/manikin_test/`, credited below.

## Image credits

All test photos are from Wikimedia Commons. The copies in this report have the model's boxes drawn on them and are resized.

| Image | Original | Author | Licence |
| --- | --- | --- | --- |
| 002 | [Resusci Anne](https://commons.wikimedia.org/wiki/File:Resusci_Anne.jpg) | Phil Parker from Leamington Spa, UK | CC BY 2.0 |
| 003 | [Resusci Anne - CPR dummy](https://commons.wikimedia.org/wiki/File:Resusci_Anne_-_CPR_dummy.jpg) | \~aorta\~ | CC BY 2.0 |
| 004 | [Resusci Anne - First aid training dummies](https://commons.wikimedia.org/wiki/File:Resusci_Anne_-_First_aid_training_dummies.jpg) | John Haslam from Dornoch, Scotland | CC BY 2.0 |
| 005 | [Resusci Anne without rubber face](https://commons.wikimedia.org/wiki/File:Resusci_Anne_without_rubber_face.jpg) | Pitke | CC BY-SA 4.0 |
| 008 | [Lifeguards' practice mannequin at Bigbury](https://commons.wikimedia.org/wiki/File:Lifeguards%27_practice_mannequin_at_Bigbury.jpg) | Jason Ballard | CC BY 2.0 |
| 009 | [Lifesaving dummy at Chesapeake Beach Water Park (50865282067)](https://commons.wikimedia.org/wiki/File:Lifesaving_dummy_at_Chesapeake_Beach_Water_Park_(50865282067).png) | Ben Schumin from Montgomery Village, Maryland, USA | CC BY-SA 2.0 |
| 010 | [Rescue dummy downtown Montpelier VT July 2023](https://commons.wikimedia.org/wiki/File:Rescue_dummy_downtown_Montpelier_VT_July_2023.jpg) | Artaxerxes | CC BY-SA 4.0 |
| 011 | [Sea Rescue Dummy (54699804735)](https://commons.wikimedia.org/wiki/File:Sea_Rescue_Dummy_(54699804735).jpg) | Kristof Zerbe | CC BY-SA 4.0 |
| 013 | [Laerdal Little Family QCPR training manikins in carrying bag, Bosnia and Herzegovina (2026)-bs](https://commons.wikimedia.org/wiki/File:Laerdal_Little_Family_QCPR_training_manikins_in_carrying_bag,_Bosnia_and_Herzegovina_(2026)-bs.jpg) | Minja Klarić | CC BY-SA 4.0 |
| 021 | [Crash test dummy of Toyota 16 October 2003](https://commons.wikimedia.org/wiki/File:Crash_test_dummy_of_Toyota_16_October_2003.jpg) | Morio | CC BY-SA 3.0 |
| 023 | [Female Crash Test Dummy - THOR 5th](https://commons.wikimedia.org/wiki/File:Female_Crash_Test_Dummy_-_THOR_5th.jpg) | Lin Pan | CC BY-SA 3.0 |
| 024 | [IIHS crash test dummy in Hyundai Tucson](https://commons.wikimedia.org/wiki/File:IIHS_crash_test_dummy_in_Hyundai_Tucson.jpg) | Brady Holt | CC BY 3.0 |
| 025 | [Christmas Mannequin Alteration Store, Miami FL](https://commons.wikimedia.org/wiki/File:Christmas_Mannequin_Alteration_Store,_Miami_FL.jpg) | Phillip Pessar | CC BY 2.0 |
| 027 | [Holt Renfrew Mannequins](https://commons.wikimedia.org/wiki/File:Holt_Renfrew_Mannequins.jpg) | Colin Rose | CC BY 2.0 |
| 028 | [Mannequins Unclad, Closed Store Downtown Miami FL](https://commons.wikimedia.org/wiki/File:Mannequins_Unclad,_Closed_Store_Downtown_Miami_FL.jpg) | Phillip Pessar | CC BY 2.0 |
| 029 | [Mannequins in Galeries de la Capitale 3](https://commons.wikimedia.org/wiki/File:Mannequins_in_Galeries_de_la_Capitale_3.jpg) | Wilfredo Rodríguez (Wilfredor) | CC BY-SA 4.0 |
| 030 | [Hairdresser training head (mannequin head) from company L'Image, No.1](https://commons.wikimedia.org/wiki/File:Hairdresser_training_head_(mannequin_head)_from_company_L%27Image,_No.1.jpg) | Pittigrilli | CC BY-SA 4.0 |
| 031 | [Hairdresser training head (mannequin head) from company L'Image, No.2](https://commons.wikimedia.org/wiki/File:Hairdresser_training_head_(mannequin_head)_from_company_L%27Image,_No.2.jpg) | Pittigrilli | CC BY-SA 4.0 |
| 035 | [Hairdresser training head (mannequin head) from company L'Image, No.6](https://commons.wikimedia.org/wiki/File:Hairdresser_training_head_(mannequin_head)_from_company_L%27Image,_No.6.jpg) | Pittigrilli | CC BY-SA 4.0 |
| 037 | [Discarded Mannequin Legs, Alley Between Halsted Street and Emerald Avenue, Bridgeport, Chicago, IL (54837905703)](https://commons.wikimedia.org/wiki/File:Discarded_Mannequin_Legs,_Alley_Between_Halsted_Street_and_Emerald_Avenue,_Bridgeport,_Chicago,_IL_(54837905703).jpg) | Warren LeMay from Chicago, IL, United States | CC BY-SA 4.0 |
| 039 | [Leg and Ankle Warmers, Nishiki Market, Kyoto, Japan (239956081)](https://commons.wikimedia.org/wiki/File:Leg_and_Ankle_Warmers,_Nishiki_Market,_Kyoto,_Japan_(239956081).jpg) | Jay Bergesen | CC BY 2.0 |
| 040 | [Shop window in Bielsko-Biała, Poland - Socks on mannequin legs - Fashion in 2021](https://commons.wikimedia.org/wiki/File:Shop_window_in_Bielsko-Bia%C5%82a,_Poland_-_Socks_on_mannequin_legs_-_Fashion_in_2021.jpg) | Silar | CC BY-SA 4.0 |
| 051 | [Pediatric CPR training mannequin (infant)-bs](https://commons.wikimedia.org/wiki/File:Pediatric_CPR_training_mannequin_(infant)-bs.jpg) | Minja Klarić | CC BY-SA 4.0 |
| 055 | [2004072705d hr - A mannequin, on display at the Future Warrior exhibit, shows off the upper torso of the 2010 Future Force Warrior uniform system](https://commons.wikimedia.org/wiki/File:2004072705d_hr_-_A_mannequin,_on_display_at_the_Future_Warrior_exhibit,_shows_off_the_upper_torso_of_the_2010_Future_Force_Warrior_uniform_system.jpg) | Phil Copeland | Public domain |
| 056 | [Corrugated fiberboard cartons and female mannequin at Hall B, World Trade Center 20240906](https://commons.wikimedia.org/wiki/File:Corrugated_fiberboard_cartons_and_female_mannequin_at_Hall_B,_World_Trade_Center_20240906.jpg) | Solomon203 | CC BY-SA 4.0 |
| 057 | [Female & Male Mannequin Torsos - Greenwood Louisiana Flea Market](https://commons.wikimedia.org/wiki/File:Female_%26_Male_Mannequin_Torsos_-_Greenwood_Louisiana_Flea_Market.jpg) | Steve Snodgrass | CC BY 2.0 |
| 058 | [Plates, Collectibles, and Hatted Female Mannequin Torso - Greenwood Louisiana Flea Market](https://commons.wikimedia.org/wiki/File:Plates,_Collectibles,_and_Hatted_Female_Mannequin_Torso_-_Greenwood_Louisiana_Flea_Market.jpg) | Steve Snodgrass | CC BY 2.0 |
| 059 | [Records, Chair, and Male Mannequin Torso](https://commons.wikimedia.org/wiki/File:Records,_Chair,_and_Male_Mannequin_Torso.jpg) | Steve Snodgrass | CC BY 2.0 |
| 060 | [Unemployed mannequin torsos, Old Bazaar, Antalya, Turkey](https://commons.wikimedia.org/wiki/File:Unemployed_mannequin_torsos,_Old_Bazaar,_Antalya,_Turkey.jpg) | Sharon Hahn Darlin | CC BY 2.0 |
| 065 | [Balaclava as suggested fashion piece for winter 2018 - modelled by ModelTanja](https://commons.wikimedia.org/wiki/File:Balaclava_as_suggested_fashion_piece_for_winter_2018_-_modelled_by_ModelTanja.jpg) | Tobias ToMar Maier | CC BY-SA 3.0 |
| 067 | [Mannequins in Display Window - DPLA - cb3e760cb712f7b962a94b2b70d32aff](https://commons.wikimedia.org/wiki/File:Mannequins_in_Display_Window_-_DPLA_-_cb3e760cb712f7b962a94b2b70d32aff.jpg) | unknown | Public domain |
| 068 | [Mannequins on Display in Short North - DPLA - 0ffeb7f2e8075b85474b4df6564b0242](https://commons.wikimedia.org/wiki/File:Mannequins_on_Display_in_Short_North_-_DPLA_-_0ffeb7f2e8075b85474b4df6564b0242.jpg) | unknown | Public domain |
