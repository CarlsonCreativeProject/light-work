const examples = [
  {
    "name": "Studio Select",
    "icon": "<g fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.7\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path d=\"M3 8V5a2 2 0 0 1 2-2h3m8 0h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m8 0h3a2 2 0 0 0 2-2v-3\"/><circle cx=\"12\" cy=\"9\" r=\"3\"/><path d=\"M6.5 17.5a5.7 5.7 0 0 1 11 0\"/></g>",
    "scenes": [
      {
        "label": "Full pose",
        "tip": "The red mask shows which parts of the portrait Studio Select protects during cleanup.",
        "split": 37,
        "before": "assets/process/pose-before.webp",
        "after": "assets/process/pose-after.webp"
      },
      {
        "label": "Hairline",
        "tip": "Look closely at the soft edge where individual curls meet the paper.",
        "split": 50,
        "before": "assets/process/hair-before.webp",
        "after": "assets/process/hair-after.webp"
      },
      {
        "label": "Fingertips",
        "tip": "The mask follows the fingertips and leaves the gaps between them open for cleanup.",
        "split": 45,
        "before": "assets/process/hand-before.webp",
        "after": "assets/process/hand-after.webp"
      }
    ]
  },
  {
    "name": "Remove Tool",
    "icon": "<path fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.68\" stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"M4.6 17.6 14 8.2m-9.4 9.4a1.45 1.45 0 0 0 0 2.05l.8.8a1.45 1.45 0 0 0 2.05 0l9.3-9.3a1.45 1.45 0 0 0 0-2.05l-.8-.8a1.45 1.45 0 0 0-2.05 0m-1.8 1.9 2.8 2.8M18.8 2.5v3.8m-1.9-1.9h3.8\"/><circle cx=\"6.2\" cy=\"8.2\" r=\"0.95\" fill=\"currentColor\"/><circle cx=\"8.5\" cy=\"5\" r=\"0.75\" fill=\"currentColor\"/><circle cx=\"4.4\" cy=\"11.4\" r=\"0.65\" fill=\"currentColor\"/>",
    "scenes": [
      {
        "label": "Floor scuffs",
        "tip": "The middle brush strokes play at 12× speed. Compare the cleaned floor and the shadow beneath the shoe.",
        "split": 49,
        "video": "assets/demos/remove-scuffs.mp4",
        "before": "assets/demos/remove-scuffs-before.webp",
        "after": "assets/demos/remove-scuffs-after.webp"
      },
      {
        "label": "Blemishes",
        "tip": "Tap individual spots and apply the repairs together.",
        "split": 50,
        "video": "assets/demos/remove-portrait.mp4",
        "before": "assets/demos/remove-portrait-before.webp",
        "after": "assets/demos/remove-portrait-after.webp"
      },
      {
        "label": "Studio floor",
        "tip": "Brush across the dark strip below the dancer’s feet.",
        "split": 50,
        "video": "assets/demos/remove-floor.mp4",
        "before": "assets/demos/remove-floor-before.webp",
        "after": "assets/demos/remove-floor-after.webp"
      },
      {
        "label": "Small distractions",
        "tip": "Brush over a small mark along the edge of the costume.",
        "split": 50,
        "video": "assets/demos/remove-detail.mp4",
        "before": "assets/demos/remove-detail-before.webp",
        "after": "assets/demos/remove-detail-after.webp"
      }
    ]
  },
  {
    "name": "Crop and Expand",
    "icon": "<path fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.72\" stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"M7 3.25v13.8H20.8M3.25 7H17v13.8\"/>",
    "scenes": [
      {
        "label": "Wider framing",
        "tip": "Drag across the left edge to see how Light Work extends the paper while keeping the dancer in place.",
        "split": 33,
        "before": "assets/demos/expand-before.webp",
        "after": "assets/demos/expand-after.webp",
        "video": "assets/demos/expand.mp4"
      }
    ]
  },
  {
    "name": "Smooth Background",
    "icon": "<path fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.72\" stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"M7.6 11.7 15.8 3.4a1.45 1.45 0 0 1 2.1 2L9.7 13.8M7.6 11.7c-1.92-.24-3.35 1.06-3.47 2.59-.07.85-.4 1.31-1.32 1.91 2.9.57 5.95-.3 6.89-2.4Z\"/><path fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.72\" stroke-linejoin=\"round\" stroke-linecap=\"round\" d=\"M11.8 16.7c2.2 0 2.3-2 4.6-2s2.3 2 5.1 2M7.4 20.7h14.1\"/>",
    "scenes": [
      {
        "label": "Uneven paper",
        "tip": "Look just above the raised hand to see how the brush softens uneven patches in the paper.",
        "split": 49,
        "before": "assets/demos/smooth-before.webp",
        "after": "assets/demos/smooth-after.webp",
        "video": "assets/demos/smooth.mp4"
      }
    ]
  },
  {
    "name": "Refine Selection Brush",
    "icon": "<path fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.72\" stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"M7.6 11.7 15.8 3.4a1.45 1.45 0 0 1 2.1 2L9.7 13.8M7.6 11.7c-1.92-.24-3.35 1.06-3.47 2.59-.07.85-.4 1.31-1.32 1.91 2.9.57 5.95-.3 6.89-2.4Z\"/><path fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.72\" stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"M6.4 21h6.1v-6.5h7.9\"/><circle cx=\"6.4\" cy=\"21\" r=\"1.28\" fill=\"currentColor\"/><circle cx=\"20.4\" cy=\"14.5\" r=\"1.28\" fill=\"currentColor\"/>",
    "scenes": [
      {
        "label": "Thumb highlight",
        "tip": "Brush over the bright highlight on the thumb to bring it back inside the subject mask.",
        "split": 37,
        "before": "assets/demos/refine-before.webp",
        "after": "assets/demos/refine-after.webp",
        "video": "assets/demos/refine.mp4"
      }
    ]
  },
  {
    "name": "Smooth Selection Edge",
    "icon": "<path fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.72\" stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"M7.6 11.7 15.8 3.4a1.45 1.45 0 0 1 2.1 2L9.7 13.8M7.6 11.7c-1.92-.24-3.35 1.06-3.47 2.59-.07.85-.4 1.31-1.32 1.91 2.9.57 5.95-.3 6.89-2.4Z\"/><path fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.65\" stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"M8.3 20.4c5.6 0 5.6-7.15 12.85-7.15M12.75 15.12l1.42-1.86m2.35-1.7 1.75-.6\"/>",
    "scenes": [
      {
        "label": "Hand contour",
        "tip": "Drag across the white notches along the hand to see how one stroke smooths the red mask.",
        "split": 65,
        "before": "assets/demos/feather-before.webp",
        "after": "assets/demos/feather-after.webp",
        "video": "assets/demos/feather.mp4"
      }
    ]
  },
  {
    "name": "Shift Selection Edge",
    "icon": "<path fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.72\" stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"M7.6 11.7 15.8 3.4a1.45 1.45 0 0 1 2.1 2L9.7 13.8M7.6 11.7c-1.92-.24-3.35 1.06-3.47 2.59-.07.85-.4 1.31-1.32 1.91 2.9.57 5.95-.3 6.89-2.4Z\"/><path fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.72\" stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"M8 19.5h13m-10.7-2.3L8 19.5l2.3 2.3m8.4-4.6 2.3 2.3-2.3 2.3\"/>",
    "scenes": [
      {
        "label": "Hand",
        "tip": "Adjust the mask along the outside of the hand without moving the rest of the selection.",
        "split": 63,
        "before": "assets/demos/shift-hand-before.webp",
        "after": "assets/demos/shift-hand-after.webp",
        "video": "assets/demos/shift-hand.mp4"
      },
      {
        "label": "Upper arm",
        "tip": "Move the mask inward along the arm to exclude a thin strip of backdrop.",
        "split": 47,
        "before": "assets/demos/shift-arm-before.webp",
        "after": "assets/demos/shift-arm-after.webp",
        "video": "assets/demos/shift-arm.mp4"
      }
    ]
  },
  {
    "name": "Lasso",
    "icon": "<path fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.72\" stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"M8.1 16.5C5 16 3 14.5 3 12.2c0-3.7 4.1-7.2 9.5-7.7 4.5-.4 8.5 1.62 8.5 5.1 0 3.15-3.82 6.56-9.04 6.9-3 .2-5.47-.4-5.47-1.95 0-.8.74-1.17 1.55-1.05 1.98.3 2.26 3.05 3.95 4.8.94.97 2.06 1.52 3.57 1.52\"/>",
    "scenes": [
      {
        "label": "Shoulder",
        "tip": "Trace the curve of the shoulder to remove a sliver of gray paper from the mask.",
        "split": 45,
        "before": "assets/demos/lasso-before.webp",
        "after": "assets/demos/lasso-after.webp",
        "video": "assets/demos/lasso.mp4"
      }
    ]
  },
  {
    "name": "Polygonal Lasso",
    "icon": "<path fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.72\" stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"M4 9.2 12.7 4 21 8.5l-1.6 8.3-9.5 2.9L4 9.2Zm5.9 10.5 4.6 2.1\"/><circle cx=\"4\" cy=\"9.2\" r=\"1.37\" fill=\"currentColor\"/><circle cx=\"12.7\" cy=\"4\" r=\"1.37\" fill=\"currentColor\"/><circle cx=\"21\" cy=\"8.5\" r=\"1.37\" fill=\"currentColor\"/><circle cx=\"19.4\" cy=\"16.8\" r=\"1.37\" fill=\"currentColor\"/><circle cx=\"9.9\" cy=\"19.7\" r=\"1.37\" fill=\"currentColor\"/>",
    "scenes": [
      {
        "label": "Elbow",
        "tip": "Click around the elbow to add the missing edge to the mask.",
        "split": 52,
        "before": "assets/demos/polygon-before.webp",
        "after": "assets/demos/polygon-after.webp",
        "video": "assets/demos/polygon.mp4"
      }
    ]
  }
];
