

"""The NGBoost Tweedie distribution and scores"""
import numpy as np
import scipy as sp
from scipy.optimize import brentq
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

#def quasi_loglik(p, y, X):
#    """
#    Negative quasi-log-likelihood for power parameter estimation by local minima
#    """
#    #try:
#    #print("p:",p)
#    fam = sm.families.Tweedie(var_power=p, link=sm.families.links.Log())
#    model = sm.GLM(X, y, family=fam)
#    res = model.fit()
#    #mu = model.mu.mean()
#    #phi = model.scale
#    #ll_obs = fam.loglike_obs(X, mu, scale=phi).sum()
#    llf = res.llf
#    print(llf, p)
#    if np.isfinite(llf):
#        return -float(llf)
#    return 1e10
#        
#        #return 1e10 # Fallback on inf
#    #except Exception:
#    #    return 1e10 # Fallback on undefined/NaN
#

#def quasi_loglik(p, Y):
#    #fam = sm.families.Tweedie(var_power=p, link=sm.families.links.Log())
#    mu = np.maximum(np.mean(Y), 1e-10)
#    phi = np.mean((Y - mu)**2 / mu**p)
    # quasi-log-likelihood (up to constant)
#    return -np.sum((Y - mu)**2 / (2 * phi * mu**p))

def quasi_p_fitting(p, Y, phi, mu=None):
    """
    Extended quasi-likelihood (EQL) for a single-sample Tweedie-type model.
    
    Parameters
    ----------
    Y : array-like
        Observed data.
    p : float
        Variance power parameter (Var(Y) ∝ μ^p).
    mu : float, optional
        Mean. If None, uses np.mean(Y).
    phi : float, optional
        Dispersion parameter (default 1.0).
    """
    Y = np.asarray(Y)
    if mu is None:
        mu = np.maximum(np.mean(Y), 1e-12)

    if np.isclose(p, 1):
        # Poisson-like limit
        Q = np.sum(Y * np.log(mu) - mu)
    elif np.isclose(p, 2):
        # Gamma-like limit
        Q = np.sum(-Y / mu - np.log(mu))
    else:
        term = (
            Y ** (2 - p)
            - (2 - p) * Y * mu ** (1 - p)
            + (1 - p) * mu ** (2 - p)
        )
        Q = -np.sum(term / ((1 - p) * (2 - p)))
    return Q / phi


class TweedieLogScore(LogScore):
    def score(self, Y):
        #ll_obs = []
        #print(self.power)
        p = np.mean(self.power) # Each set of observations should be assumed to come from the same family of distributions
        phi = self.phi
        mu = self.mu
        #mu = np.clip(self.mu, 1e-6, 1e6)
        #phi = np.clip(phi, 1e-3, 1e3)
        #print(p)
        #for p in self.power:
        #print("p: ", self.power)
        fam = sm.families.Tweedie(var_power=p, link=sm.families.links.Log())
        ll_obs = fam.loglike_obs(Y, mu, scale=phi)
        ll_obs = np.nan_to_num(ll_obs, nan=self.eps, posinf=1e10, neginf=-1e10)
        #print(ll_obs)
        #print(-ll_obs)
        return -ll_obs

    def d_score(self, Y):
        """
        Gradient of the Extended Quasi-Likelihood (EQL) w.r.t. parameters [p, mu, log(phi)].
        Based on statsmodels Tweedie implementation.
        """
        eps = 1e-6
        mu = np.maximum(self.mu, eps) # Enforcing non-zero for these parameters
        #phi = np.maximum(softplus(self.log_phi, self.eps), eps)
        phi = self.phi
        p = self.power
        #log_phi = self.log_phi

        # d/dmu 
        #d_mu = (Y - mu) * mu**(-p) / phi - (p / (2 * mu))
        d_mu = (Y - mu) * mu**(-p) / phi   
        #d_mu = np.clip(d_mu, -1e3, 1e3)

        # d/dphi 
        k1, k2 = 1 - p, 2 - p
        #N = Y**k2 - k2 * Y * mu**k1 + k1 * mu**k2

        #d_phi = -0.5 / phi + N / (phi**2 * k1 * k2)
        #C = (Y**k2 - k2*np.log(Y)*mu**k1 + k1*mu**k2)
        Q = (Y**k2 / k2) - (Y * mu**k1 / k1) + (mu**k2 / k2)
        d_log_phi = -0.5 + Q / (2 * phi) # Derivative of log(phi) for stabilisation
        #d_log_phi = - C  / phi*k1*k2
        #d_log_phi = (-0.5 + Q / (2 * phi)) * (1 - np.exp(-log_phi)) / (1 + np.exp(-log_phi)) # Softplus derivative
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
        #d_p = (-0.5 * np.log(mu) - (Np * D - Q * Dp) / (phi * D**2)) / np.abs((-0.5 * np.log(mu) - (Np * D - Q * Dp) / (phi * D**2)))
        d_p = np.zeros_like(mu) # Not allowing boosting to update p for now

        # stack into shape (n_obs, n_params)
        grad = np.column_stack([d_p, d_mu, d_log_phi])
        #print("grad:", grad)
        grad = np.nan_to_num(grad, nan=eps, posinf=1e10, neginf=-1e10)
        #grad = np.clip(grad, -1e3, 1e3)
        #print("grad:", grad)
        return grad

    #def metric(self, n_mc_samples=None):
    #    """
    #    Compute Fisher Information using statsmodels Tweedie family methods.
    #    """
    #    eps = 1e-6
    #    p = np.mean(self.power)
    #    mu = self.mu
    #    phi = self.phi
    #    
    #    # Create Tweedie family object
    #    fam = sm.families.Tweedie(var_power=p, link=sm.families.links.Log())
    #    
    #    # Compute variance function and its derivative
    #    V = fam.variance(mu)  # V(μ) = μ^p
    #    dV_dmu = p * mu**(p-1)  # V'(μ)
    #    
    #    n_obs = len(mu)
    #    n_params = 3
    #    FI = np.zeros((n_params, n_params))
    #    
    #    for i in range(n_obs):
    #        mu_i, phi_i = mu[i], phi[i]
    #        V_i = V[i]
    #        dV_i = dV_dmu[i]
    #        
    #        # Fisher Information components for quasi-likelihood
    #        # F_μμ = V'(μ)/[φV(μ)²] 
    #        F_mu_mu = dV_i / (phi_i * V_i**2)
    #        
    #        # F_φφ = 1/(2φ²)
    #        F_phi_phi = 1 / (2 * phi_i**2)
    #        
    #        # For log(φ) parameterization: F_log_φ,log_φ = φ² * F_φφ = 1/2
    #        F_logphi_logphi = 0.5
    #        
    #        # Cross terms (typically zero for orthogonal parameterization)
    #        F_mu_logphi = 0
    #        F_p_mu = 0  # If treating p as fixed
    #        F_p_logphi = 0
    #        
    #        # Build Fisher Information matrix
    #        FI_local = np.array([
    #            [0,         F_p_mu,      F_p_logphi],
    #            [F_p_mu,    F_mu_mu,     F_mu_logphi],
    #            [F_p_logphi, F_mu_logphi, F_logphi_logphi]
    #        ])
    #        
    #        FI += FI_local
    #    
    #    # Regularization
    #    FI += np.eye(n_params) * eps
    #    
    #    return FI

    def metric(self, n_mc_samples=2):
        gradients = []
        for _ in range(n_mc_samples):
            Y_sample = self.sample(1)[0]
            grads = self.d_score(Y_sample)
            gradients.extend(grads)
        
        FI = np.mean([np.outer(g, g) for g in gradients], axis=0)
        # Regularised Fischer information to avoid singular matrices at small gradients, which Tweedie is especially prone to
        FI += np.eye(FI.shape[0]) * 1e-6
        #print(FI.mean())
        return FI
    
    #def metric(self, n_mc_samples=100):
    #    Y_sample = self.sample(1)[0]
    #    grads = self.d_score(Y_sample)
    #    FI = np.mean([np.outer(g, g) for g in grads], axis=0)
    #    FI += np.eye(FI.shape[0]) * 1e-6
    #    return FI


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
        #self.phi = softplus(self.log_phi, self.eps)  
        self.phi = np.exp(self.log_phi)
        self.phi = np.nan_to_num(self.phi, nan=self.eps, posinf=1e10, neginf=-1e10)
        self.phi[self.phi <= self.eps] = self.eps
        #self.log_phi[self.log_phi == 0] = self.eps
        # initialise tweedie model based on parameters 
        #self.dist = sm.families.Tweedie(var_power=self.power, link=sm.families.links.Log())


    def fit(Y):
        # use Y to fit model
        n_obs = len(Y)
        ones = np.ones(n_obs)
        # Optimize p in an interval, using quasi-log-likelihood
        tweedie_model_init = sm.GLM(Y, ones, family=sm.families.Tweedie(var_power=1.5))
        res = tweedie_model_init.fit()
        phi_init = np.maximum(tweedie_model_init.scale, 1e-3)
        res_opt = minimize_scalar(quasi_p_fitting, bounds=(1.01, 1.99), args=(Y, phi_init), method="bounded")
        #res = minimize_scalar(lambda p: -quasi_loglik(p, Y), bounds=(1.01, 1.99), method='bounded')
        p_opt = res_opt.x
        #print(p_opt, res_opt.success, res_opt.fun)
        # Refit model with optimised p value
        tweedie_model_opt = sm.GLM(Y, ones, family=sm.families.Tweedie(var_power=p_opt))
        #print(tweedie_model_opt.iweights)
        #print(tweedie_model_opt.endog)
        #print(tweedie_model_opt.df_resid)
        #print(tweedie_model_opt.freq_weights)
        #print(Y.mean())
        #print(tweedie_model_opt.fit().mu.mean())
        #p_opt = tweedie_model_opt.estimate_tweedie_power(mu=Y.mean(), method='brentq', low=1.01, high=1.99)
        #print(p_opt)
        #tweedie_model_opt = sm.GLM(Y, ones, family=sm.families.Tweedie(var_power=p_opt))
        res = tweedie_model_opt.fit()
        mu = tweedie_model_opt.mu
        mu = mu.mean()
        scale = np.maximum(tweedie_model_opt.scale, 1e-3)
        log_phi = np.log(scale)
        log_phi = np.nan_to_num(log_phi, nan=1e-3, posinf=1e10, neginf=-1e10)
        #mu = Y.mean()
        #p_opt = tweedie_model_opt.estimate_tweedie_power(mu=Y.mean(), method='brentq', low=1.01, high=1.99)
        print(p_opt, mu, log_phi)
        return np.array([p_opt, mu, log_phi])
    

    #def fit(Y):
    #    """
    #    Fit Tweedie parameters (p, mu, phi) using the Pearson estimating equation approach.
    #    """
    #    n_obs = len(Y)
    #    ones = np.ones((n_obs, 1))
#
    #    # Step 1. Get initial mu (mean) from a simple GLM assuming p=1.5
    #    fam_init = sm.families.Tweedie(var_power=1.5, link=sm.families.links.Log())
    #    model_init = sm.GLM(Y, ones, family=fam_init)
    #    res_init = model_init.fit()
    #    mu = res_init.mu
#
    #    # Step 2. Estimate Tweedie power (p) via Pearson estimating equation
    #    def psi_p(power):
    #        # Compute scale for this power
    #        scale = np.mean((Y - mu)**2 / (mu**power))
    #        # Compute Pearson function ψ(p)
    #        psi_val = np.sum(((Y - mu)**2 / (scale * mu**power) - 1) * np.log(mu))
    #        return psi_val
#
    #    # Find root ψ(p) = 0
    #    p_opt = brentq(psi_p, 1.01, 1.99)
#
    #    # Step 3. Refit with optimized p
    #    fam_opt = sm.families.Tweedie(var_power=p_opt, link=sm.families.links.Log())
    #    tweedie_model_opt = sm.GLM(Y, ones, family=fam_opt)
    #    res = tweedie_model_opt.fit()
#
    #    mu = res.mu.mean()
    #    scale = max(res.scale, 1e-6)
    #    log_phi = np.log(scale)
    #    print(p_opt, mu, phi)
#
    #    return np.array([p_opt, mu, log_phi])


    #def fit(Y, low=1.01, high=1.99, eps=1e-10):
    #    """
    #    Estimate Tweedie parameters (p, mu, phi) for a marginal (non-regression) fit.
    #    Allows zeros in Y (compound Poisson–Gamma case, 1 < p < 2).
    #    """
    #    Y = np.asarray(Y)
    #    Y = Y[np.isfinite(Y)]  # drop NaN/infs
    #    mu = np.mean(Y)
    #    mu = np.maximum(mu, eps)
#
    #    def psi_p(power):
    #        mu_safe = np.maximum(mu, eps)
    #        scale = np.mean((Y - mu_safe)**2 / mu_safe**power)
    #        psi_val = np.sum(((Y - mu_safe)**2 / (scale * mu_safe**power) - 1) * np.log(mu_safe))
    #        return psi_val
#
    #    f_low, f_high = psi_p(low), psi_p(high)
    #    print(f_low, f_high)
    #    #if np.isnan(f_low) or np.isnan(f_high) or f_low * f_high > 0:
    #    
    #    res = minimize_scalar(lambda p: abs(psi_p(p)), bounds=(low, high), method="bounded")
    #    p_opt = res.x
    #    print(res)
    #    #else:
    #    #    p_opt = brentq(psi_p, low, high)
#
    #    phi = np.mean((Y - mu)**2 / np.maximum(mu, eps)**p_opt)
    #    log_phi = np.log(np.maximum(phi, eps))
    #    print(p_opt, mu, log_phi)
#
    #    return np.array([p_opt, mu, log_phi])

    def sample(self, m):
        n_obs = self.mu.size
        sample = []
        #print(self.mu)
        #print(self.phi)
        #print(self.power)
        for i in range(m):
            mu = self.mu[i]
            phi = self.phi[i]
            p = self.power[i]
            sample.append(np.array(tweedie(p=p, mu=mu, phi=phi).rvs(size=n_obs)))
        #print("mu:", mu,"\n", "phi", phi, "\n", "p:", p )
        # return a list of arrays of shape (n_obs,)
        #print(sample)
        return sample


    #def sample(self, m):
    #    res = tweedie(p=self.power, mu=self.mu, phi=self.phi).rvs(m)
    #    return res
        # return m samples from the distribution
        
    #def __getattr__(self, name):
    #    # store model attributes in the user-facing form regardless of how they're handled internally
    #    print("GETATTR CALLED WITH name:", name)
    #    if name in dir(self.dist):
    #        if name == "mean":
    #            return self.mu
    #        if name == "mu":
    #            return self.mu
    #        else: 
    #            return getattr(self.dist, name)
    #    return None
    
    def mean(self):
        print("mean called!")
        return self.mu

    @property
    def params(self):
        return {"p": self.power, "mu": self.mu, "phi": self.phi} #)softplus(self.log_phi, self.eps)  }
