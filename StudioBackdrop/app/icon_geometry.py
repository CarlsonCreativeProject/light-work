"""Vector geometry from the approved icon study, on a shared 24-unit grid."""

SVG_FRAGMENTS = {
    "more": (
        '<circle cx="5" cy="12" r="1.85" fill="currentColor"/>'
        '<circle cx="12" cy="12" r="1.85" fill="currentColor"/>'
        '<circle cx="19" cy="12" r="1.85" fill="currentColor"/>'
    ),
    "swap": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M3.5 '
        '7.5h16.8m-4.1-4 4 4-4 4M20.5 16.5H3.7m4.1-4-4 4 4 4"/>'
    ),
    "straighten": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="m3.1 14.7 '
        '14.7-8.5 3.1 5.3-14.7 8.5zM7.7 12l1.3 2.2m2.4-4.3 1.3 2.2m2.4-4.3 1.3 2.2"/>'
    ),
    "shade": (
        '<circle cx="12" cy="12" r="8.6" fill="none" stroke="currentColor" stroke-width="1.72"/>'
        '<path fill="currentColor" d="M12 3.4a8.6 8.6 0 0 0 0 17.2Z"/>'
    ),
    "reset_crop": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M5.2 '
        '10a7.4 7.4 0 1 1 1.55 7.15M4.8 5.4v5h5"/>'
    ),
    "cancel_crop": (
        '<circle cx="12" cy="12" r="8.6" fill="none" stroke="currentColor" stroke-width="1.72"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M8.7 '
        '8.7l6.6 6.6m0-6.6-6.6 6.6"/>'
    ),
    "apply_crop": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M5.2 12.2 '
        '9.6 16.6 18.9 7.4"/>'
    ),
    "Inspect": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M2.6 '
        '12c2.6-4.1 5.76-6.2 9.4-6.2s6.8 2.1 9.4 6.2c-2.6 4.1-5.76 6.2-9.4 6.2S5.2 16.1 2.6 12Z"/>'
        '<circle cx="12" cy="12" r="2.65" fill="none" stroke="currentColor" stroke-width="1.72"/>'
    ),
    "Brush": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M9.1 14.8 '
        '18.3 4.4q1.35-1.5 2.54-.4 1.2 1.14-.08 2.5L11.5 17.2M9.1 14.8c-2.54-.4-4.5 1.02-4.72 3.42-.09.97-.42 1.62-1.38 2.3 '
        '3.32.57 6.57-.1 7.86-2.08q.45-.7.64-1.24Z"/>'
    ),
    "Lasso": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M4 9.2 '
        '12.7 4 21 8.5l-1.6 8.3-9.5 2.9L4 9.2Zm5.9 10.5 4.6 2.1"/>'
        '<circle cx="4" cy="9.2" r="1.37" fill="currentColor"/>'
        '<circle cx="12.7" cy="4" r="1.37" fill="currentColor"/>'
        '<circle cx="21" cy="8.5" r="1.37" fill="currentColor"/>'
        '<circle cx="19.4" cy="16.8" r="1.37" fill="currentColor"/>'
        '<circle cx="9.9" cy="19.7" r="1.37" fill="currentColor"/>'
    ),
    "Freehand": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M8.1 '
        '16.5C5 16 3 14.5 3 12.2c0-3.7 4.1-7.2 9.5-7.7 4.5-.4 8.5 1.62 8.5 5.1 0 3.15-3.82 6.56-9.04 6.9-3 .2-5.47-.4-5.47-1.95 '
        '0-.8.74-1.17 1.55-1.05 1.98.3 2.26 3.05 3.95 4.8.94.97 2.06 1.52 3.57 1.52"/>'
    ),
    "intelligent": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M8.1 '
        '18.7a3.55 3.55 0 0 1-5-5l7.4-7.4a3.55 3.55 0 0 1 5 5zM7.8 9.1l5.1 5.1M18.2 3.4v4.5m-2.3-2.25h4.6"/>'
        '<circle cx="20" cy="10" r="0.85" fill="currentColor"/>'
    ),
    "adaptive": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M9 4H5a1 '
        '1 0 0 0-1 1v4m11-5h4a1 1 0 0 1 1 1v4m0 6v4a1 1 0 0 1-1 1h-4m-6 0H5a1 1 0 0 1-1-1v-4M9 12h6m-3-3v6"/>'
    ),
    "clone": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M8.9 '
        '14.2c1.3-1.6 1-3.2.35-4.8-.88-2.08-.21-5.26 2.75-5.26s3.63 3.18 2.75 5.26c-.65 1.6-.95 3.2.35 4.8h3.7a1.2 1.2 0 0 1 1.2 '
        '1.2v2.15H4V15.4a1.2 1.2 0 0 1 1.2-1.2Zm-3.5 6.35h13.2"/>'
    ),
    "overflow": (
        '<circle cx="5" cy="12" r="1.35" fill="currentColor"/>'
        '<circle cx="12" cy="12" r="1.35" fill="currentColor"/>'
        '<circle cx="19" cy="12" r="1.35" fill="currentColor"/>'
    ),
    "gradient": (
        '<rect x="3" y="5" width="18" height="14" rx="1.3" fill="none" stroke="currentColor" stroke-width="1.72"/>'
        '<rect x="4" y="6" width="2.22" height="12" rx="0" fill="currentColor" opacity="0.12"/>'
        '<rect x="7.1" y="6" width="2.22" height="12" rx="0" fill="currentColor" opacity="0.27"/>'
        '<rect x="10.2" y="6" width="2.22" height="12" rx="0" fill="currentColor" opacity="0.44"/>'
        '<rect x="13.3" y="6" width="2.22" height="12" rx="0" fill="currentColor" opacity="0.62"/>'
        '<rect x="16.4" y="6" width="2.22" height="12" rx="0" fill="currentColor" opacity="0.81"/>'
        '<rect x="18.8" y="6" width="2.22" height="12" rx="0" fill="currentColor" opacity="1"/>'
    ),
    "smooth_mask": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M7.6 11.7 '
        '15.8 3.4a1.45 1.45 0 0 1 2.1 2L9.7 13.8M7.6 11.7c-1.92-.24-3.35 1.06-3.47 2.59-.07.85-.4 1.31-1.32 1.91 2.9.57 5.95-.3 '
        '6.89-2.4Z"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" d="M8.3 '
        '20.4c5.6 0 5.6-7.15 12.85-7.15M12.75 15.12l1.42-1.86m2.35-1.7 1.75-.6"/>'
    ),
    "soften_mask": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M7.6 11.7 '
        '15.8 3.4a1.45 1.45 0 0 1 2.1 2L9.7 13.8M7.6 11.7c-1.92-.24-3.35 1.06-3.47 2.59-.07.85-.4 1.31-1.32 1.91 2.9.57 5.95-.3 '
        '6.89-2.4Z"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" '
        'stroke-linejoin="round" d="M8 19.5h13m-10.7-2.3L8 19.5l2.3 2.3m8.4-4.6 2.3 2.3-2.3 2.3"/>'
    ),
    "refine_mask": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M7.6 11.7 '
        '15.8 3.4a1.45 1.45 0 0 1 2.1 2L9.7 13.8M7.6 11.7c-1.92-.24-3.35 1.06-3.47 2.59-.07.85-.4 1.31-1.32 1.91 2.9.57 5.95-.3 '
        '6.89-2.4Z"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M6.4 '
        '21h6.1v-6.5h7.9"/>'
        '<circle cx="6.4" cy="21" r="1.28" fill="currentColor"/>'
        '<circle cx="20.4" cy="14.5" r="1.28" fill="currentColor"/>'
    ),
    "smooth": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M7.6 11.7 15.8 3.4a1.45 1.45 0 0 1 2.1 2L9.7 13.8M7.6 11.7c-1.92-.24-3.35 1.06-3.47 2.59-.07.85-.4 1.31-1.32 1.91 2.9.57 5.95-.3 6.89-2.4Z"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linejoin="round" stroke-linecap="round" d="M11.8 16.7c2.2 0 2.3-2 4.6-2s2.3 2 5.1 2M7.4 20.7h14.1"/>'
    ),
    "remove": (
        '<path fill="none" stroke="currentColor" stroke-width="1.68" stroke-linecap="round" stroke-linejoin="round" d="M4.6 17.6 '
        '14 8.2m-9.4 9.4a1.45 1.45 0 0 0 0 2.05l.8.8a1.45 1.45 0 0 0 2.05 0l9.3-9.3a1.45 1.45 0 0 0 0-2.05l-.8-.8a1.45 1.45 0 0 '
        '0-2.05 0m-1.8 1.9 2.8 2.8M18.8 2.5v3.8m-1.9-1.9h3.8"/>'
        '<circle cx="6.2" cy="8.2" r="0.95" fill="currentColor"/>'
        '<circle cx="8.5" cy="5" r="0.75" fill="currentColor"/>'
        '<circle cx="4.4" cy="11.4" r="0.65" fill="currentColor"/>'
    ),
    "eraser": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="m4 13.3 '
        '9.2-9.2a1.35 1.35 0 0 1 1.9 0l5 5a1.35 1.35 0 0 1 0 1.9l-8.7 8.7H8.1L4 15.6a1.6 1.6 0 0 1 0-2.3Zm4.1-4.1 8.15 '
        '8.15m-4.85 2.35h9.5"/>'
    ),
    "crop": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M7 '
        '3.25v13.8H20.8M3.25 7H17v13.8"/>'
    ),
    "preferences": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M10 '
        '3.5h4l.55 2.35 1.55.9 2.31-.7 2 3.45-1.75 1.65v1.75l1.75 1.65-2 3.45-2.31-.7-1.55.9-.55 '
        '2.35h-4l-.55-2.35-1.55-.9-2.31.7-2-3.45 1.75-1.65v-1.75L3.59 9.5l2-3.45 2.31.7 1.55-.9Z"/>'
        '<circle cx="12" cy="12" r="2.7" fill="none" stroke="currentColor" stroke-width="1.72"/>'
    ),
    "performance": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M3.5 '
        '17.8a8.5 8.5 0 0 1 17 0M6.2 12.4l1.1 1.1M12 9.8v1.45m3.2 2.15-2.65 3.75"/>'
        '<circle cx="12" cy="17.8" r="1.12" fill="currentColor"/>'
    ),
    "scratch": (
        '<rect x="3.4" y="5.2" width="17.2" height="13.6" rx="2" fill="none" stroke="currentColor" stroke-width="1.72"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M3.4 '
        '14.3h17.2"/>'
        '<circle cx="7" cy="16.55" r="0.73" fill="currentColor"/>'
        '<circle cx="10.1" cy="16.55" r="0.73" fill="currentColor"/>'
    ),
    "keyboard": (
        '<rect x="2.9" y="5.7" width="18.2" height="12.6" rx="2" fill="none" stroke="currentColor" stroke-width="1.72"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" d="M6.7 '
        '14.45h.1m3.45 0h7.15"/>'
        '<circle cx="6.8" cy="9.9" r="0.78" fill="currentColor"/>'
        '<circle cx="10.25" cy="9.9" r="0.78" fill="currentColor"/>'
        '<circle cx="13.7" cy="9.9" r="0.78" fill="currentColor"/>'
        '<circle cx="17.4" cy="9.9" r="0.78" fill="currentColor"/>'
    ),
    "export": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M12 '
        '15.2V3.2m-4.2 4.3L12 3.3l4.2 4.2M4.5 13.65v5.8a.95.95 0 0 0 .95.95h13.1a.95.95 0 0 0 .95-.95v-5.8"/>'
    ),
    "retry": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M19.1 '
        '10.5a7.25 7.25 0 1 0 .02 4.15m.55-8.8v4.9h-4.9"/>'
    ),
    "selection_subtract": (
        '<path fill="currentColor" d="M4.85 4h10a.85.85 0 0 1 .85.85v2.6H8.3a.85.85 0 0 0-.85.85v7.4h-2.6a.85.85 0 0 '
        '1-.85-.85v-10a.85.85 0 0 1 .85-.85Z"/>'
        '<rect x="8.3" y="8.3" width="11.7" height="11.7" rx=".85" fill="none" stroke="currentColor" stroke-width="1.7"/>'
    ),
    "selection_intersect": (
        '<rect x="4" y="4" width="11.7" height="11.7" rx=".85" fill="none" stroke="currentColor" stroke-width="1.7"/>'
        '<rect x="8.3" y="8.3" width="11.7" height="11.7" rx=".85" fill="none" stroke="currentColor" stroke-width="1.7"/>'
        '<rect x="8.3" y="8.3" width="7.4" height="7.4" fill="currentColor"/>'
    ),
    "grid": (
        '<rect x="3.9" y="3.9" width="6.45" height="6.45" rx="1.05" fill="none" stroke="currentColor" stroke-width="1.72"/>'
        '<rect x="13.65" y="3.9" width="6.45" height="6.45" rx="1.05" fill="none" stroke="currentColor" stroke-width="1.72"/>'
        '<rect x="3.9" y="13.65" width="6.45" height="6.45" rx="1.05" fill="none" stroke="currentColor" stroke-width="1.72"/>'
        '<rect x="13.65" y="13.65" width="6.45" height="6.45" rx="1.05" fill="none" stroke="currentColor" stroke-width="1.72"/>'
    ),
    "retouch": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M10 '
        '5H5.3a1.3 1.3 0 0 0-1.3 1.3v12.4A1.3 1.3 0 0 0 5.3 20h12.4a1.3 1.3 0 0 0 1.3-1.3V14M8.65 15.4l.9-3.55 8.5-8.5a1 1 0 0 1 '
        '1.4 0l1.2 1.2a1 1 0 0 1 0 1.4l-8.5 8.55-3.5.9m7.95-10.6 2.6 2.6"/>'
    ),
    "unapproved": (
        '<circle cx="12" cy="12" r="8.45" fill="none" stroke="currentColor" stroke-width="1.72"/>'
    ),
    "approve": (
        '<circle cx="12" cy="12" r="8.45" fill="none" stroke="currentColor" stroke-width="1.72"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M8.3 '
        '12.1l2.4 2.45 5-5.05"/>'
    ),
    "alert": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M11 '
        '4.8a1.15 1.15 0 0 1 2 0l7.6 13.3a1.2 1.2 0 0 1-1 1.8H4.4a1.2 1.2 0 0 1-1-1.8ZM12 9v4.8"/>'
        '<circle cx="12" cy="16.75" r="0.85" fill="currentColor"/>'
    ),
    "fit": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M3.9 '
        '9.05V5.3a1.4 1.4 0 0 1 1.4-1.4h3.75m5.9 0h3.75a1.4 1.4 0 0 1 1.4 1.4v3.75m0 5.9v3.75a1.4 1.4 0 0 1-1.4 1.4h-3.75m-5.9 '
        '0H5.3a1.4 1.4 0 0 1-1.4-1.4v-3.75"/>'
    ),
    "compare": (
        '<rect x="3.3" y="5" width="17.4" height="14" rx="1.45" fill="none" stroke="currentColor" stroke-width="1.72"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M12 '
        '5v14"/>'
        '<path fill="currentColor" opacity=".24" d="M4.6 6.15h6.4v11.7H4.6Z"/>'
    ),
    "photo": (
        '<rect x="3.4" y="4.8" width="17.2" height="14.4" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.72"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" d="M3.7 16.2 '
        '8.4 12l3.05 2.7 3.85-3.8 5.1 4.85"/>'
        '<circle cx="8.35" cy="8.55" r="1.03" fill="currentColor"/>'
    ),
    "search": (
        '<circle cx="10.55" cy="10.55" r="5.35" fill="none" stroke="currentColor" stroke-width="1.72"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="m14.35 '
        '14.35 5.45 5.45"/>'
    ),
    "close": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M6.8 '
        '6.8l10.4 10.4m0-10.4L6.8 17.2"/>'
    ),
    "previous": (
        '<path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" d="M14.85 '
        '5.85 8.7 12l6.15 6.15"/>'
    ),
    "next": (
        '<path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" d="M9.15 5.85 '
        '15.3 12l-6.15 6.15"/>'
    ),
    "undo": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="m8.5 '
        '4.75-4.85 4.6 4.85 4.6M4 9.35h9.95a4.9 4.9 0 0 1 0 9.8H11.4"/>'
    ),
    "redo": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="m15.5 '
        '4.75 4.85 4.6-4.85 4.6M20 9.35h-9.95a4.9 4.9 0 0 0 0 9.8h2.55"/>'
    ),
    "outline": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M7.25 '
        '4.5H4.5v2.75m6.15-2.75h2.7m3.4 0h2.75v2.75m0 3.4v2.7m0 3.4v2.75h-2.75m-3.4 0h-2.7m-3.4 0H4.5v-2.75m0-3.4v-2.7"/>'
    ),
    "eye_off": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M4.4 4.4 '
        '19.6 19.6m-4.6-13.25c2.42.77 4.6 2.65 6.4 5.65a18.6 18.6 0 0 1-2.96 3.57m-3.3 2.15c-4.65 1.49-8.94-.41-12.54-5.72 '
        '1.09-1.71 2.26-3.05 3.55-4.08"/>'
    ),
    "pause": (
        '<rect x="6.25" y="4.7" width="3.85" height="14.6" rx="1.0" fill="currentColor"/>'
        '<rect x="13.9" y="4.7" width="3.85" height="14.6" rx="1.0" fill="currentColor"/>'
    ),
    "resume": (
        '<path fill="currentColor" d="M7.1 5.4a1.05 1.05 0 0 1 1.6-.9l10.1 6.6a1.05 1.05 0 0 1 0 1.8L8.7 19.5a1.05 1.05 0 0 '
        '1-1.6-.9Z"/>'
    ),
    "stop": (
        '<rect x="4.8" y="4.8" width="14.4" height="14.4" rx="2.1" fill="currentColor"/>'
    ),
    "selection_replace": (
        '<rect x="5.6" y="5.6" width="12.8" height="12.8" rx="1.1" fill="currentColor"/>'
    ),
    "selection_add": (
        '<path fill="currentColor" d="M4.85 4h7.9a.85.85 0 0 1 .85.85v5.55h5.55a.85.85 0 0 1 .85.85v7.9a.85.85 0 0 '
        '1-.85.85h-7.9a.85.85 0 0 1-.85-.85V13.6H4.85a.85.85 0 0 1-.85-.85v-7.9A.85.85 0 0 1 4.85 4Z"/>'
    ),
    "help": (
        '<circle cx="12" cy="12" r="8.45" fill="none" stroke="currentColor" stroke-width="1.72"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M9.35 '
        '9.27a2.7 2.7 0 0 1 5.28.65c0 1.95-2.63 2.05-2.63 3.73"/>'
        '<circle cx="12" cy="16.35" r="0.87" fill="currentColor"/>'
    ),
    "dropdown_chevron": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M7 9.4l5 '
        '4.95 5-4.95"/>'
    ),
    "stepper_up": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M7.5 13.8 '
        '12 9.5l4.5 4.3"/>'
    ),
    "stepper_down": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M7.5 10.2 '
        '12 14.5l4.5-4.3"/>'
    ),
    "scratch_move_up": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M12 '
        '19V5.2M7.5 9.7 12 5.2l4.5 4.5"/>'
    ),
    "scratch_move_down": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M12 '
        '5v13.8m-4.5-4.5 4.5 4.5 4.5-4.5"/>'
    ),
    "checkbox_mixed": (
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M8 '
        '12h8"/>'
    ),
    "grid_pending": (
        '<circle cx="12" cy="12" r="8.45" fill="none" stroke="currentColor" stroke-width="1.72"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M12 '
        '7.25V12l3.4 2"/>'
    ),
    "grid_failed": (
        '<circle cx="12" cy="12" r="8.45" fill="none" stroke="currentColor" stroke-width="1.72"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M12 '
        '7.5v5.25"/>'
        '<circle cx="12" cy="16.25" r="0.86" fill="currentColor"/>'
    ),
    "grid_active": (
        '<circle cx="12" cy="12" r="8.5" fill="none" stroke="currentColor" stroke-width="1.72" opacity="0.32"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round" d="M12 '
        '3.5a8.5 8.5 0 0 1 8.5 8.5"/>'
    ),
    "preference_switch_off": (
        '<rect x="2" y="6.33" width="20" height="11.33" rx="5.66" fill="currentColor" opacity="0.4"/>'
        '<circle cx="7.66" cy="11.99" r="4.33" fill="currentColor"/>'
    ),
    "preference_switch_on": (
        '<rect x="2" y="6.33" width="20" height="11.33" rx="5.66" fill="currentColor" opacity="0.78"/>'
        '<circle cx="16.33" cy="11.99" r="4.33" fill="currentColor"/>'
    ),
    "surround_255": (
        '<rect x="2.25" y="4.7" width="19.5" height="14.6" rx="3" fill="#ffffff" stroke="currentColor" stroke-width="1" '
        'stroke-opacity="0.45"/>'
    ),
    "surround_213": (
        '<rect x="2.25" y="4.7" width="19.5" height="14.6" rx="3" fill="#d5d5d5" stroke="currentColor" stroke-width="1" '
        'stroke-opacity="0.45"/>'
    ),
    "surround_135": (
        '<rect x="2.25" y="4.7" width="19.5" height="14.6" rx="3" fill="#878787" stroke="currentColor" stroke-width="1" '
        'stroke-opacity="0.45"/>'
    ),
    "surround_71": (
        '<rect x="2.25" y="4.7" width="19.5" height="14.6" rx="3" fill="#474747" stroke="currentColor" stroke-width="1" '
        'stroke-opacity="0.45"/>'
    ),
    "surround_44": (
        '<rect x="2.25" y="4.7" width="19.5" height="14.6" rx="3" fill="#2c2c2c" stroke="currentColor" stroke-width="1" '
        'stroke-opacity="0.45"/>'
    ),
    "surround_0": (
        '<rect x="2.25" y="4.7" width="19.5" height="14.6" rx="3" fill="#000000" stroke="currentColor" stroke-width="1" '
        'stroke-opacity="0.45"/>'
    ),
    "overlay_ffe772": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#ffe772"/>'
    ),
    "overlay_ffbc86": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#ffbc86"/>'
    ),
    "overlay_ff9eb0": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#ff9eb0"/>'
    ),
    "overlay_ceadff": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#ceadff"/>'
    ),
    "overlay_91d7ff": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#91d7ff"/>'
    ),
    "overlay_92f3cb": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#92f3cb"/>'
    ),
    "overlay_ffdd00": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#ffdd00"/>'
    ),
    "overlay_ff851b": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#ff851b"/>'
    ),
    "overlay_ff4141": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#ff4141"/>'
    ),
    "overlay_ff3abe": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#ff3abe"/>'
    ),
    "overlay_00ebff": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#00ebff"/>'
    ),
    "overlay_4aee67": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#4aee67"/>'
    ),
    "overlay_ffffff": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#ffffff"/>'
    ),
    "overlay_bfc2ce": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#bfc2ce"/>'
    ),
    "overlay_27282e": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#27282e"/>'
    ),
    "overlay_8855f6": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#8855f6"/>'
    ),
    "overlay_237bff": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#237bff"/>'
    ),
    "overlay_00b199": (
        '<rect x="3.45" y="3.45" width="17.1" height="17.1" rx="0" fill="#00b199"/>'
    ),
}

ICON_ALIASES = {
    "lasso": "Freehand",
    "polygonal_lasso": "Lasso",
    "check": "apply_crop",
    "eye": "Inspect",
    "crop_help": "help",
    "dropdown_check": "apply_crop",
    "surround_check": "apply_crop",
    "surround_native_check": "apply_crop",
    "checkbox_check": "apply_crop",
    "scratch_checkbox_check": "apply_crop",
    "grid_reviewed": "apply_crop",
    "grid_needs_review": "alert",
    "native_search_clear": "close",
}
