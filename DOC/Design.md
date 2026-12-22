# FocusGuard AI — UI Design System

**Document status:** Initial design direction  
**Version:** 0.1

## 1. Design direction

FocusGuard AI should feel like a calm, focused desktop productivity tool. The interface should prioritize the webcam preview and current monitoring state without looking like a surveillance control panel.

**Design keywords:** Calm, minimal, clear, focused, trustworthy, accessible.

## 2. Theme

Initial recommendation: dark theme with restrained accent colors. A light theme may be added later.

### Color tokens

| Token | Hex | Intended use |
|---|---|---|
| `background` | `#10141C` | Main application background |
| `surface` | `#191F2A` | Cards and panels |
| `surface_elevated` | `#222B38` | Raised elements and hover states |
| `text_primary` | `#F3F6FA` | Main text |
| `text_secondary` | `#A8B2C1` | Secondary labels |
| `border` | `#303B4A` | Dividers and outlines |
| `accent` | `#55B7A8` | Primary actions and positive focus indicators |
| `info` | `#69A7E8` | Informational state |
| `warning` | `#E6B65C` | Caution and uncertain state |
| `danger` | `#E46D72` | Phone/away/drowsiness alert emphasis |
| `success` | `#65B98A` | Completed actions and healthy system status |

Use color with text and/or icons. Never communicate a state through color alone.

## 3. Typography

Recommended font stack:
- Primary: Inter.
- Fallback: system sans-serif.
- Monospace: JetBrains Mono for FPS, debug values, and technical metrics.

### Type scale

| Style | Size | Weight | Usage |
|---|---:|---|---|
| Page title | 26 px | Semibold | Main page heading |
| Section heading | 18 px | Semibold | Panel titles |
| Card title | 15 px | Semibold | Metric labels |
| Body | 14 px | Regular | Main interface copy |
| Secondary | 12 px | Regular | Helper text and metadata |
| Metric | 24–30 px | Bold | Timer and key statistics |
| Debug | 12 px | Medium | FPS and model values |

Use consistent line height and avoid dense text inside live monitoring panels.

## 4. Layout proposal

### Main dashboard

```text
┌──────────────────────────────────────────────────────────────┐
│ FocusGuard AI                              Settings   Help   │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  LIVE CAMERA                                  SESSION        │
│  ┌──────────────────────────────────────┐    ┌─────────────┐ │
│  │                                      │    │  00:25:14   │ │
│  │          Webcam preview              │    │  Session    │ │
│  │                                      │    ├─────────────┤ │
│  │   Face landmarks / phone box         │    │  FOCUSED    │ │
│  │                                      │    │  Current    │ │
│  └──────────────────────────────────────┘    └─────────────┘ │
│                                                              │
│  DETECTION STATUS                                            │
│  Face: Present   Eyes: Open   Head: Forward   Phone: None    │
│                                                              │
│  SESSION SUMMARY                                             │
│  Focus time     Distraction     Phone alerts     Away        │
│                                                              │
│  [ Start Session ] [ End Session ] [ Mute Alerts ]           │
└──────────────────────────────────────────────────────────────┘
```

## 5. Component rules

- Use consistent spacing based on an 8 px grid.
- Use rounded cards with restrained borders.
- Keep the camera preview as the primary visual element.
- Make Start/Stop controls easy to find.
- Show whether the camera is active.
- Keep debug metrics available but visually secondary.
- Use short, plain-language alert messages.
- Avoid flashing effects and unnecessary animation.
- Provide loading, camera-unavailable, no-face, and model-error states.
- Do not show a high-precision focus score that implies measurement of mental attention.

## 6. Status presentation

| State | Suggested label | Suggested treatment |
|---|---|---|
| Focused | `FOCUSED` | Accent/positive |
| Looking away | `DISTRACTED` | Warning |
| Sustained eye closure | `POSSIBLE DROWSINESS` | Warning |
| Phone object found | `PHONE DETECTED` | Danger |
| Face absent | `AWAY` | Neutral/warning |
| Unreliable evidence | `UNKNOWN` | Neutral |

Include explanatory subtext where helpful, e.g. “Head direction outside your configured range for 5 seconds.”

## 7. Accessibility

- Maintain readable text contrast.
- Do not rely on color alone.
- Support keyboard navigation for primary controls.
- Provide visual equivalents for voice alerts.
- Make alert volume and mute settings user-controlled.
- Avoid rapid flashing or motion-heavy effects.

## 8. Design decisions confirmed

- **UI framework:** Implemented using **PySide6** widgets (`interface/dashboard.py`, `interface/components.py`).
- **Camera preview:** Resizable `QLabel` preserving aspect ratio (`Qt.AspectRatioMode.KeepAspectRatio`).
- **Charts:** Lightweight `QPainter` horizontal bar chart (`StateBarChartWidget`) rendered inside the Session History & Analytics dialog.
- **Theme:** Dark theme matching the color tokens above.
