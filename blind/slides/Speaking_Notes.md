# Speaking notes

## Slide 2: What was asked, and where it stands
We were asked for five things. Go row by row. Say clearly that all HDC numbers are on the official test photos, which were never used for training.

## Slide 3: The method: estimate the blur first, then deblur with the matching network
Walk through the boxes. The only input is the blurred photo. The blur of an out-of-focus lens is a disk, so one number, its radius, describes it. That radius also tells us the level.

## Slide 4: Kernel estimation: when we know the true kernel, we recover it
We blur sharp photos with a kernel we choose, add noise, then estimate it. The picture uses the sharp and blurred pair and recovers the whole kernel. The table is the harder test: only the blurred photo is used, and only the radius is estimated. The real HDC kernels come out 2 to 7 percent low because they are not perfect disks. At level 19 the test failed on 2 of 5 images.

## Slide 5: PSF estimation: our radius matches the blur HDC actually photographed
HDC photographed one black dot at every level. Out of focus it becomes a disk: that is the real PSF. The green circle was computed only from blurred text photos, never from this dot. It lands on the edge of the real disk.

## Slide 6: The PSF estimate stays within 4% from level 6 to level 19
The grey points are measured from HDC line photos, the green ones are our blind estimates. Be open about light blur: at levels 0 to 4 we are 12 to 43 percent low, but that is only 1 to 6 pixels.

## Slide 7: Level unknown, no calibration photo: every level from 0 to 15 passes
Each test photo goes in without its level. Grey bars are our earlier models with the true level and the calibration photo given. Green bars get nothing. At levels 10 to 15 the networks were retrained on training photos with the background estimated from the photo itself. The estimated level was more than one level off for only 3 of 640 photos.

## Slide 8: A level 15 photo, deblurred with nothing but the photo itself
Show this one slowly. Left is what the camera saw. The system worked out the level on its own. Point out the mistakes too: H was read as Id, T as I, and s9 as xJ.

## Slide 9: Why level 15 used to fail: its test photos are blurred less than its training photos
This was open at the last review. The blind estimator answered it. Level 15 was trained on a blur of about 119 pixels, but its test photos have about 109, in between level 14 and 15. Training each network with some neighbouring-level photos covers the gap. We changed two things at once, the background and the neighbouring photos, so we cannot say how much each one gave.

## Slide 10: Zoomed photos: estimate the zoom, undo it, then deblur
Zoom changes both the letter size and the blur size, so the networks see something they were not trained on. We estimate zoom from line spacing, or from the three-line layout when lines merge. Limits: it assumes the HDC page layout, and this test used the calibration photo and the earlier networks. At level 12 with no zoom the correction costs accuracy, 89 to 81 percent.

## Slide 11: Other documents: one general model, trained without any HDC photo
This model was trained on computer-made pages and on real scanned forms from the FUNSD training set, blurred by computer. It is tested on forms and invoices it never saw. Lower is better here, because the chart shows error. The orange line shows what happens when the true radius is given: the gap to the green line is the cost of estimating the radius. Be honest: the scans were blurred by computer, not photographed out of focus.

## Slide 12: What still needs work
End by being direct about limits. These are the next steps, in order.