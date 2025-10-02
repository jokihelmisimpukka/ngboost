"""The NGBoost Tweedie distribution and scores"""
import numpy as np
import scipy as sp
# import tweedie model (using smyth and Dunn's fourier inverse computation implementation on R)
from rpy2.robjects.packages import importr
from rpy2.robjects import numpy2ri
import rpy2.robjects as ro
tweedie_r = importr("tweedie")
#statmod = importr("statmod")
#rutils = importr("utils")
#rbase = importr("base")
#rstats = importr("stats")
#rgraphics = importr("graphics")
import statsmodels.api as sm
from scipy.optimize import minimize_scalar
from ngboost.distns.distn import RegressionDistn
from ngboost.scores import LogScore

import numpy as np
from tweedie import tweedie
import csv


def quasi_loglik(p, y, X):
    """
    Negative quasi-log-likelihood for power parameter estimation by local minima
    """
    try:
        fam = sm.families.Tweedie(var_power=p, link=sm.families.links.log())
        model = sm.GLM(X, y, family=fam)
        res = model.fit()
        return -res.llf   # negate because we want to maximize
    except Exception:
        return np.inf    
        

class TweedieLogScore(LogScore):
    def score(self, Y):
        #from rpy2.robjects.numpy2ri import numpy2ri
        #ro.conversion.py2ri = numpy2rir
        with (ro.default_converter + numpy2ri.converter).context():
            Y_r = ro.conversion.get_conversion().py2rpy(Y)
        d = tweedie_r.dtweedie_inversion(Y, mu=self.mu, phi=self.phi, power=self.power)
        return -np.log(d)

    def d_score(self, Y): #NOT FINISHED
        D = tweedie_r.dtweedie_dldphi(Y, power=self.power, mu = self.mu, phi = self.phi)
        return D


class Tweedie(RegressionDistn):
    '''Implementation for the compound-poisson-gamma reparametrisation of the Tweedie EDM with power parameter 1 < p < 2. \\
    The distribution is determined by the power parameter p, mean mu and disperion parameter phi. \\
    The score evaluation is based on the fourier inversion method of Dunn and Smyth ()'''

    n_params = 3 
    scores = [TweedieLogScore]

    def __init__(self, params):
        super().__init__(params)
        self.power = params[0]     
        self.link = 1 - params[0] # according to the documentation of statmod                      
        self.mu = params[1]
        self.phi = params[2]
        # initialise tweedie model based on parameters 
        self.dist = sm.families.Tweedie(var_power = self.power)
        self.eps = 1e-10


    def fit(Y):
        # use Y to fit model
        ones = np.ones(len(Y))
        # Optimize p in an interval, using quasi-log-likelihood
        res_opt = minimize_scalar(quasi_loglik, bounds=(1.01, 1.99), args=(ones, Y), method="bounded")
        p_opt = res_opt.x
        # Refit model with optimised p value
        tweedie_model_opt = sm.GLM(Y, ones, family=sm.families.Tweedie(var_power=p_opt))
        res = tweedie_model_opt.fit()
        mu = tweedie_model_opt.mu
        mu = mu.mean()
        scale = tweedie_model_opt.scale
        return np.array([p_opt, mu, scale])

    def sample(self, m):
        res = tweedie(p=self.power, mu=self.mu, phi=self.phi).rvs(m)
        return res
        # return m samples from the distribution
        
    def __getattr__(self, name):
        # store model attributes in the user-facing form regardless of how they're handled internally
        if name in dir(self.dist):
            return getattr(self.dist, name)
        return None

    @property
    def params(self):
        return {"p": self.power, "mu": self.mu, "phi": self.phi}
