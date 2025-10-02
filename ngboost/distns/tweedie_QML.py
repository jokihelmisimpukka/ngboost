"""The NGBoost Tweedie distribution and scores"""
import numpy as np
import scipy as sp
# import tweedie model (using smyth and Dunn's fourier inverse computation implementation on R)
#from rpy2.robjects.packages import importr
#from rpy2.robjects import numpy2ri
#import rpy2.robjects as ro
#tweedie_r = importr("tweedie")
#import warnings
#warnings.filterwarnings('ignore')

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
        #print("p:",p)
        fam = sm.families.Tweedie(var_power=p, link=sm.families.links.Log())
        model = sm.GLM(X, y, family=fam)
        res = model.fit()
        llf = res.llf
        if np.isfinite(llf):
            return -float(llf)
        return 1e10 # Fallback on inf
    except Exception:
        return 1e10 # Fallback on undefined/NaN

class TweedieLogScore(LogScore):
    def score(self, Y):
        #ll_obs = []
        eps = 1e-6
        #print(self.power)
        p = np.mean(self.power) # Each set of observations should be assumed to come from the same family of distributions
        phi = np.maximum(softplus(self.log_phi, eps), eps)
        mu = self.mu
        #mu = np.clip(self.mu, 1e-6, 1e6)
        #phi = np.clip(self.phi, 1e-6, 1e6)
        #print(p)
        #for p in self.power:
        #print("p: ", self.power)
        fam = sm.families.Tweedie(var_power=p, link=sm.families.links.Log())
        ll_obs = fam.loglike_obs(Y, mu, scale=phi)
        ll_obs = np.nan_to_num(ll_obs, nan=self.eps, posinf=1e10, neginf=-1e10)
        #print(-ll_obs)
        return -ll_obs

    def d_score(self, Y):
        """
        Gradient of the Extended Quasi-Likelihood (EQL) w.r.t. parameters [p, mu, log(phi)].
        Based on statsmodels Tweedie implementation.
        """
        eps = 1e-6
        mu = np.maximum(self.mu, eps) # Enforcing non-zero and positivity for mu
        #phi = np.maximum(self.phi, eps)
        phi = np.maximum(softplus(self.log_phi, eps), eps)
        #log_phi = self.log_phi
        p = self.power

        # d/dmu 
        #d_mu = (Y - mu) * mu**(-p) / phi - (p / (2 * mu))
        d_mu = (Y - mu) * mu**(-p) / phi 
        #d_mu = np.clip(d_mu, -1e3, 1e3)

        # d/dphi 
        k1, k2 = 1 - p, 2 - p
        #N = Y**k2 - k2 * Y * mu**k1 + k1 * mu**k2

        #d_phi = -0.5 / phi + N / (phi**2 * k1 * k2)
        Q = (Y**k2 / k2) - (Y * mu**k1 / k1) + (mu**k2 / k2)
        d_log_phi = -0.5 + Q / (2 * phi) # Derivative of log(phi) for stabilisation

        #d_log_phi = (-0.5 + Q / (2 * phi)) * (1 - np.exp(-self.log_phi)) / (1 + np.exp(-self.log_phi)) # Softplus derivative
        #if d_log_phi.mean() < 0.1:
        #    print(d_log_phi)
        # purkka constraint on phi to hopefully stop divergence
        #d_phi = np.clip(d_phi, -1e3, 1e3)
        #d_log_phi = np.maximum(d_log_phi, 1e-3)
        #print(d_log_phi)

        # d/dp : derivative wrt variance power parameter p
        #Np = (
        #    -Y**k2 * np.log(Y)                # derivative of Y^k2
        #    + Y * mu**k1                      # term from cross product
        #    + k2 * Y * mu**k1 * np.log(mu)    # derivative wrt mu^k1
        #    - mu**k2                          # derivative of mu^k2
        #    - k1 * mu**k2 * np.log(mu)        # log term
        #)
        #D = k1 * k2
        #Dp = -(3 - 2 * p)   # derivative of denominator wrt p
        #d_p = -0.5 * np.log(mu) - (Np * D - Q * Dp) / (phi * D**2)
        #d_log_p = p * d_p
        d_p = np.zeros_like(mu) # Not allowing boosting to update p for now

        # stack into shape (n_obs, n_params)
        grad = np.column_stack([d_p, d_mu, d_log_phi])
        #print("grad:", grad)
        grad = np.nan_to_num(grad, nan=eps, posinf=1e10, neginf=-1e10)
        #grad = np.clip(grad, -1e3, 1e3)
        #print("grad:", grad)
        return grad

    def metric(self, n_mc_samples=100):
        Y_sample = self.sample(1)[0]
        grads = self.d_score(Y_sample)
        FI = np.mean([np.outer(g, g) for g in grads], axis=0)
        FI += np.eye(FI.shape[0]) * 1e-6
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
        self.eps = 1e-6
        #self.log_power = params[0]
        #self.power = np.exp(self.log_power)
        self.power = params[0]
        #print(self.power)
        self.power[self.power < 1] = 1 + self.eps 
        self.power[self.power > 2] = 2 - self.eps               
        self.mu = params[1]
        self.mu[self.mu <= self.eps] = self.eps
        self.log_phi = params[2]
        #self.log_phi = np.nan_to_num(self.log_phi, nan=self.eps, posinf=1e10, neginf=-1e10)
        #self.log_phi[np.abs(self.log_phi) <= 1e-3] = self.eps
        self.phi = np.nan_to_num(softplus(params[2], self.eps), nan=self.eps, posinf=1e10, neginf=-1e10)
        #print(self.log_phi)
        #print(self.phi)
        #self.phi = softplus(self.phi, self.eps)
        #self.phi = np.nan_to_num(self.phi, nan=self.eps, posinf=1e10, neginf=-1e10)
        #self.phi[self.phi <= self.eps] = self.eps
        #self.dist = sm.families.Tweedie(var_power=self.power, link=sm.families.links.Log())

    def fit(Y):
        #print(Y.shape)
        # use Y to fit model
        n_obs = len(Y)
        ones = np.ones(n_obs)
        # Optimize p in an interval, using quasi-log-likelihood
        res_opt = minimize_scalar(quasi_loglik, bounds=(1.01, 1.99), args=(ones, Y), method="bounded")
        p_opt = res_opt.x
        print(p_opt)
        #log_p = np.log(p_opt)
        # Refit model with optimised p value
        tweedie_model_opt = sm.GLM(Y, ones, family=sm.families.Tweedie(var_power=p_opt))
        res = tweedie_model_opt.fit()
        mu = tweedie_model_opt.mu
        mu = mu.mean()
        scale = np.maximum(tweedie_model_opt.scale, 1e-3)
        log_phi = np.log(scale)
        log_phi = np.nan_to_num(log_phi, nan=1e-3, posinf=1e10, neginf=-1e10)
        return np.array([p_opt, mu, log_phi])
    
    #def fit(Y, X=None):
    #    """
    #    Fit the Tweedie distribution to data Y (optionally using features X)
    #    Returns vectorized parameters: [p, mu, log(phi)] per observation
    #    """
    #    n_obs = len(Y)
    #    
    #    # Use features X if provided, otherwise use intercept only
    #    if X is None:
    #        X = np.ones((n_obs, 1))
    #    
    #    # Optimize p in an interval using quasi-log-likelihood
    #    res_opt = minimize_scalar(quasi_loglik, bounds=(1.01, 1.99), args=(X, Y), method="bounded")
    #    p_opt = res_opt.x
    #    
    #    # Fit GLM with optimized p
    #    tweedie_model_opt = sm.GLM(Y, X, family=sm.families.Tweedie(var_power=p_opt, link=sm.families.links.Log()))
    #    res = tweedie_model_opt.fit()
    #    
    #    # Vectorized mean per observation
    #    mu = res.fittedvalues
    #    mu = np.clip(mu, 1e-3, 1e6)  # prevent numerical issue4s
    #    
    #    # Vectorized phi (dispersion)
    #    phi = np.maximum(res.scale, 1e-3)
    #    log_phi = np.full_like(mu, np.log(np.maximum(res.scale, 1e-3)))
    #    log_phi = np.nan_to_num(log_phi, nan=1e-3, posinf=1e10, neginf=-1e10)
    #    
    #    # Vectorize p as well (optional: same p for all obs)
    #    p_vec = np.full_like(mu, p_opt)
    #    
    #    # Return parameters stacked per observation
    #    return np.column_stack([p_vec, mu, log_phi])

    def sample(self, m):
        n_obs = self.mu.size
        sample = []
        for i in range(m):
            mu = self.mu[i]
            phi = self.phi[i]
            p = self.power[i]
            sample.append(np.array(tweedie(p=p, mu=mu, phi=phi).rvs(size=n_obs)))
        return sample


    #def sample(self, m):
    #    res = tweedie(p=self.power, mu=self.mu, phi=self.phi).rvs(m)
    #    return res
        # return m samples from the distribution
        
    #def __getattr__(self, name):
    #    # store model attributes in the user-facing form regardless of how they're handled internally
    #    if name in dir(self.dist):
    #        return getattr(self.dist, name)
    #    return None
    
    def mean(self):
        return self.mu

    @property
    def params(self):
        return {"p": self.power, "mu": self.mu, "phi": softplus(self.log_phi, self.eps)}
