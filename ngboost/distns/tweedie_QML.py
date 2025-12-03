"""The NGBoost Tweedie distribution and scores"""
import numpy as np
import scipy as sp
# import tweedie model (using smyth and Dunn's fourier inverse computation implementation on R)
#from rpy2.robjects.packages import importr
#from rpy2.robjects import numpy2ri
#import rpy2.robjects as ro
#tweedie_r = importr("tweedie")

import warnings
warnings.filterwarnings('ignore')

import statsmodels.api as sm
from scipy.optimize import minimize_scalar
from ngboost.distns.distn import RegressionDistn
from ngboost.scores import LogScore

import numpy as np
from tweedie import tweedie
import csv

def softplus(x, eps=1e-6):
    """Smooth, always-positive function for scale/dispersion parameters."""
    return np.log1p(np.exp(x)) + eps

def quasi_loglik(p, y, X):
    """
    Negative quasi-log-likelihood for power parameter estimation by local minima
    """
    try:
        fam = sm.families.Tweedie(var_power=p, link=sm.families.links.Log())
        model = sm.GLM(X, y, family=fam)
        res = model.fit()
        llf = res.llf
        if np.isfinite(res.llf):
            return -float(llf)
        return 1e10 # Fallback on inf
    except Exception:
        return 1e10 # Fallback on undefined/NaN

class TweedieLogScore(LogScore):
    def score(self, Y):
        p = np.mean(self.power) # Each set of observations should be assumed to come from the same family of distributions
        phi = self.phi
        mu = self.mu
        fam = sm.families.Tweedie(var_power=p, link=sm.families.links.Log())
        ll_obs = fam.loglike_obs(Y, mu, scale=phi)
        ll_obs = np.nan_to_num(ll_obs, nan=self.eps, posinf=1e10, neginf=-1e10)
        return -ll_obs

    def d_score(self, Y):
        """
        Gradient of the Extended Quasi-Likelihood (EQL) w.r.t. parameters [p, mu, log(phi)].
        Based on statsmodels Tweedie implementation.
        """
        eps = 1e-6
        mu = np.maximum(self.mu, eps) # Enforcing non-zero for these parameters
        phi = self.phi
        p = self.power

        # d/dmu 
        d_mu = (Y - mu) * mu**(-p) / phi   

        # d/dphi 
        k1, k2 = 1 - p, 2 - p
        Q = (Y**k2 / k2) - (Y * mu**k1 / k1) + (mu**k2 / k2)
        d_log_phi = -0.5 + Q / (2 * phi) # Derivative of log(phi) for stabilisation
        #d_log_phi = (-0.5 + Q / (2 * phi)) * (1 - np.exp(-self.log_phi)) / (1 + np.exp(-self.log_phi)) # Softplus derivative
        d_p = np.zeros_like(mu) # Not allowing boosting to update p for now

        # stack into shape (n_obs, n_params)
        grad = np.column_stack([d_p, d_mu, d_log_phi])
        grad = np.nan_to_num(grad, nan=eps, posinf=1e10, neginf=-1e10)
        return grad

    #def metric(self):
    #    Y_sample = self.sample(1)[0]
    #    grads = self.d_score(Y_sample)
    #    FI = np.mean([np.outer(g, g) for g in grads], axis=0)
    #    # Regularised Fischer information to avoid singular matrices at small gradients, which Tweedie is especially prone to
    #    FI += np.eye(FI.shape[0]) * 1e-6
    #    return FI
    

    def metric(self, n_mc_samples=10):
        gradients = []
        # Empirical estimation of Godambe information matrix (ref C. C. Heyde "quasi-likelihood and its applications" (2001))
        for _ in range(n_mc_samples):
            Y_sample = self.sample(1)[0]
            grads = self.d_score(Y_sample)
            gradients.extend(grads)
        
        FI = np.mean([np.outer(g, g) for g in gradients], axis=0)
        # Ridge regularisation to avoid singular matrices at small gradients, which Tweedie is especially prone to
        FI += np.eye(FI.shape[0]) * 1e-6
        #print(FI.mean())
        return FI


class Tweedie(RegressionDistn):
    '''Implementation for the compound-poisson-gamma reparametrisation of the Tweedie EDM with power parameter 1 < p < 2. \\
    The distribution is determined by the power parameter p, mean mu and disperion parameter phi. \\
    The score evaluation is based on the Extended Quasi-Likelihood implementation in the python statsmodels library \\
    The marginal fit of sample Y is a scalar minimisation of the negative EQML wrt p. '''

    n_params = 3 
    scores = [TweedieLogScore]

    def __init__(self, params):
        super().__init__(params)
        #print("power:", params[0])
        self.eps = 1e-3
        self.power = params[0]
        # Boundaries for p
        #print(self.power)
        self.power[self.power < 1] = 1 + self.eps 
        self.power[self.power > 2] = 2 - self.eps               
        self.mu = params[1]
        self.mu[self.mu <= self.eps] = self.eps
        self.log_phi = np.maximum(params[2], np.log(np.exp(self.eps)-1))
        #self.log_phi = params[2]
        #self.phi = np.exp(self.log_phi)
        #self.log_phi[self.log_phi <= self.eps] = self.eps
        self.log_phi = np.nan_to_num(self.log_phi, nan=self.eps, posinf=1e10, neginf=-1e10)
        self.phi = softplus(self.log_phi, self.eps)  
        #self.phi = np.exp(self.log_phi)
        self.phi = np.nan_to_num(self.phi, nan=self.eps, posinf=1e10, neginf=-1e10)
        self.phi[self.phi <= self.eps] = self.eps
        #self.log_phi[self.log_phi == 0] = self.eps
        # initialise tweedie model based on parameters 
        #self.dist = sm.families.Tweedie(var_power=self.power, link=sm.families.links.Log())


    def fit(Y):
        # use Y to fit model
        n_obs = len(Y)
        ones = np.ones(n_obs)
        # Optimize p in an interval, using negative quasi-likelihood
        res_opt = minimize_scalar(quasi_loglik, bounds=(1.01, 1.99), args=(ones, Y), method="bounded")
        p_opt = res_opt.x
        # Refit model with optimised p value
        tweedie_model_opt = sm.GLM(Y, ones, family=sm.families.Tweedie(var_power=p_opt))
        res = tweedie_model_opt.fit()
        mu = tweedie_model_opt.mu
        mu = mu.mean()
        scale = np.maximum(tweedie_model_opt.scale, 1e-3)
        log_phi = np.log(scale)
        log_phi = np.nan_to_num(log_phi, nan=1e-3, posinf=1e10, neginf=-1e10)
        return np.array([p_opt, mu, log_phi])

    def sample(self, m):
        n_obs = self.mu.size
        sample = []
        for i in range(m):
            mu = self.mu[i]
            phi = self.phi[i]
            p = self.power[i]
            sample.append(np.array(tweedie(p=p, mu=mu, phi=phi).rvs(size=n_obs)))
        return sample
    
    def mean(self):
        print("mean called!")
        return self.mu

    @property
    def params(self):
        return {"p": self.power, "mu": self.mu, "phi": self.phi}
