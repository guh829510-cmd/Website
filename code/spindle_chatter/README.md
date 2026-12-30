# Speed-dependent spindle dynamics and chatter

Independent study model (Bharath R). It is not programme work. Measured data come from H. Cheng, T. L. Schmitz and G. S. Duncan, "Rotating tool point frequency response prediction using RCSA", Machining Science and Technology 11 (2007) 433-446, doi 10.1080/10910340701539866. The files `data/fig5_*.csv` and `data/fig7_*.csv` hold curves digitised for this study from Figs 5 and 7 (frequency Hz, real, imaginary in m/N, confidence). `cutting_tests.py` holds the 18 cuts read from Fig 11.

Run order (about 6 minutes on 4 cores; fitted results are stored in `data/`):

```
pip install numpy scipy matplotlib pillow
python fit_standstill.py 0 24 ; python fit_standstill.py 100 124   # 0 rpm, test bar + tool blank
python refine.py            # converge the best 16
python causes.py            # which stiffness changes: fitted to the test bar, blind on the tool blank
python fit_10k.py           # 10,000 rpm, both FRFs
python predict_cutting.py   # stability limits; cutting tests are never fitted
python checks.py            # miss distances, headstock-mode sensitivity, FRF moments
python headstock_modes.py   # effective mass and bearing strain energy of the 75 and 138 Hz modes
python figures.py           # portfolio figures
python data.py ; python stab.py ; python brg.py   # Kramers-Kronig, Floquet and bearing checks
```

`rotor.py` is the Timoshenko rotor element, `model.py` the spindle, `joint_model.py` adds the unpublished test-bar geometry as unknowns, `lobes.py` the stability limit.
