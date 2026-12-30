# Speed-dependent spindle dynamics, damping and chatter

Independent study model (Bharath R). It is not programme work. Measured data come from H. Cheng, T. L. Schmitz and G. S. Duncan, "Rotating tool point frequency response prediction using RCSA", Machining Science and Technology 11 (2007) 433-446, doi 10.1080/10910340701539866. The files `data/fig5_*.csv` and `data/fig7_*.csv` hold curves digitised for this study from Figs 5 and 7 (frequency Hz, real, imaginary in m/N, confidence). `cutting_tests.py` holds the 18 cuts read from Fig 11.

Run order (about 12 minutes on 4 cores; fitted results are stored in `data/`):

```
pip install numpy scipy matplotlib pillow
python data.py ; python rotor.py ; python stab.py ; python bearing.py   # data, element, Floquet and bearing checks
python identify.py          # noise level, SVD filter, modal fit, 40 synthetic trials
python fit_standstill.py    # 0 rpm, test bar + tool blank, 48 starts, 23 unknowns
python causes.py            # which mechanism: fitted to the test bar, blind on the tool blank
python causes.py both       # 10,000 rpm, both FRFs
python effects.py ; python shift.py      # strain energy, film stiffness, bearing-driven frequency shift
python jenkins.py           # releases the joint friction bound, compares with the sliding-joint law
python stability.py ; python band.py ; python lobes_1500.py   # stability limits; cutting tests are never fitted
python second_mode.py       # where the model fails: response above 1,200 Hz
python rank.py ; python headstock.py     # size of each effect, headstock modes
python figures.py
```

`rotor.py` is the Timoshenko rotor element and `model.py` the spindle: viscous film damping in the bearings (300 to 8,000 N s/m per station), ring-seat friction, and taper-joint friction that rotates with the shaft.

An earlier version of this folder let the loss factors reach 1.5, which is not physical and also adds stiffness. Its fitted values and cutting-depth results are superseded.
