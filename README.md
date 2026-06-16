# HoloGesture

Real-time gesture-controlled 3D visual interface built with MediaPipe, Three.js, Vite, and TypeScript.

HoloGesture turns webcam-tracked hand movement into an interactive generative graphics system. It detects hand landmarks in the browser, maps gestures into a Three.js scene, and lets users draw, manipulate a glowing cube artifact, and open a two-hand visual-effects portal without touching the keyboard or mouse.

## Features

- Real-time webcam hand tracking with MediaPipe Tasks Vision
- Thumb-index pinch drawing in screen-aligned 3D space
- Glowing hypercube structure anchored to hand gestures
- Pinch-to-grab blue cube interaction
- Finger-distance-based cube scaling
- Automatic cube return when moved near the structure center
- Two-hand rectangle portal controlled by thumb/index positions
- Seven camera-style visual effects that change as the portal moves
- Procedural cube texture, orbiting particles, additive glow lines, and animated visual trails

## Tech Stack

- TypeScript
- Vite
- Three.js
- MediaPipe Tasks Vision
- WebRTC camera access
- CSS backdrop filters and blend modes

## Gesture Controls

| Gesture | Interaction |
| --- | --- |
| Pinch thumb + index | Draw a glowing stroke |
| Open left hand / raised index | Reveal the hypercube structure |
| Pinch near the blue cube | Grab the cube |
| Open thumb/index distance while holding | Scale the cube |
| Move cube near center | Snap the cube back into the structure |
| Open thumb + index on both hands | Create the visual-effects portal |
| Move the portal rectangle | Cycle through seven camera effects |

## Getting Started

```bash
npm install
npm run dev
```

Then open the local Vite URL in a modern browser and allow camera access.

## Build

```bash
npm run build
npm run preview
```

## Notes

- Camera permission is required.
- Tracking quality depends on lighting, hand visibility, and browser performance.
- Best experienced on desktop with a stable webcam.

## Resume Description

Built a real-time browser-based computer vision interface using TypeScript, MediaPipe, and Three.js, enabling users to draw in 3D space and manipulate generative visual artifacts through webcam-tracked hand gestures. Implemented gesture recognition for pinch drawing, object grabbing/scaling, two-hand portal creation, and dynamic camera filter effects.
