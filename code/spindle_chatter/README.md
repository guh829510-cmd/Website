# Taper joint or front bearing: what softens a milling spindle at speed

Independent study (Bharath R). It is not programme work. Measured data come from H. Cheng, T. L. Schmitz and G. S. Duncan, "Rotating tool point frequency response prediction using RCSA", Machining Science and Technology 11 (2007) 433-446, doi 10.1080/10910340701539866. The files `data/fig5_*.csv` and `data/fig7_*.csv` hold curves digitised for this study from Figs 5 and 7 (frequency Hz, real, imaginary in m/N, confidence). `cutting_tests.py` holds the 18 cuts read from Fig 11.

```
pip install numpy scipy matplotlib pillow
python data.py ; python rotor.py ; python stab.py ; python bearing.py   # data, element, Floquet and bearing checks
python identify.py        # noise level, SVD filter, modal fit, 40 synthetic trials
python joint_range.py     # HSK-A63 contact FE: joint stiffness against speed, mesh and assumption checks
python fit_all.py cartR.npz ; python fit_restarts.py    # one spindle, five FRFs, bearing against unrestricted joint
python rivals.py          # joint held inside the contact-model range; damping only
python bound.py           # largest shift the joint can cause, and the joint stiffness the measured shift would need
python blind_test.py      # fitted to 0 and 10,000 rpm only, 16,000 rpm predicted from bearing theory
python stability.py cartR.npz ; python lobes.py          # cutting tests are never fitted
python joint_speed.py     # shift caused by the calculated joint change: 11 sets of assumptions, 15 spindles
python sensitivity.py     # parameter sensitivities, beam mesh convergence, strain energy, identifiability
python attachments.py     # fit one tool at 10,000 rpm, predict the other
python model_figures.py   # model section, response shapes, joint mesh, sensitivities, fits
python design.py ; python experiment.py ; python figures.py
```

`data/cart*.npz`, `fitA.npz`, `fit0.npz` are starting points from earlier fits. `blind_test.py` starts only from fits to the standstill FRFs. The stored blind results cover the eight bearing starts; the joint starts at the end of the list were not run.

An earlier version of this folder concluded that the taper joint loses half its radial stiffness. That was wrong: its fitted joint was about 30 times softer than HSK contact mechanics allows. The contact model here was built to test that conclusion.
