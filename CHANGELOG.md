# Changes

## 2.0.0

- The public element interface now uses the quadrature kernel supplied with the study. For variable area, axial mass uses the static axial coordinate obtained from integrated axial flexibility. The earlier library distributed total axial mass in fixed proportions. Results for tapered elements may change.
- The default EC quadrature order is 24. The earlier symbolic bending implementation used a 10-point mass rule. Increase the order and check convergence when needed.
- The original public element and assembly class names remain available. Private symbolic helpers have been replaced. Use the earlier source revision to reproduce the earlier implementation.
- Each of the three examples reads the study's model inputs and checks the computed coarse-mesh solution. The original example filenames are retained.
- Added a stand-alone reproduction directory, isolated run commands, software citation metadata and numerical tests. Both copyright notices from the supplied repository have been retained in the root MIT license.
- The bundled study preserves the supplied numerical data. A script description now refers to Fig. 4 for the timing plot. No numerical changes were made to the archived study scripts.
