"""Conditional action Gaussian. Factors have shape (lanes, joints, 4)."""
import math
import torch


def factor(predictions, reference):
    return (predictions - reference[:, None]).transpose(-1, -2)


def normalized(raw):
    norm = raw.square().sum((-1, -2), keepdim=True).sqrt()
    fallback = norm < 1e-6
    return torch.where(fallback, 0., raw * (math.sqrt(raw.shape[-2]) / norm.clamp_min(1e-6))), fallback


class Gaussian:
    def __init__(self, mean, sigma, raw):
        self.mean = mean
        self.L, fallback = normalized(raw)
        self.diag = (sigma.square() + .5 * fallback.squeeze(-1)).sqrt()
        self.cov = torch.diag_embed(self.diag.square()) + .5 * self.L @ self.L.mT
        self.chol = torch.linalg.cholesky_ex(self.cov)[0]
        self.log_volume = self.chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)

    def sample(self, rng):
        eps = torch.randn(self.mean.shape, generator=rng, device=self.mean.device)
        z = torch.randn((len(eps), 4, 1), generator=rng, device=eps.device)
        return self.mean + self.diag * eps + (self.L @ z).squeeze(-1) * math.sqrt(.5)

    def entropy(self):
        return self.log_volume + .5 * self.mean.shape[-1] * math.log(2 * math.pi * math.e)

    def log_prob(self, action):
        w = torch.linalg.solve_triangular(self.chol, (action-self.mean).unsqueeze(-1), upper=False)
        return -self.log_volume - .5 * self.mean.shape[-1] * math.log(2 * math.pi) - .5 * w.square().sum((-1, -2))

    def kl(self, other):
        rhs = torch.cat((self.chol, (self.mean-other.mean).unsqueeze(-1)), -1)
        w = torch.linalg.solve_triangular(other.chol, rhs, upper=False)
        return other.log_volume - self.log_volume + .5 * (w.square().sum((-1, -2))-self.mean.shape[-1])


def check():
    for width in (16, 20, 22):
        check_width(width)


def check_width(width):
    from torch.distributions import MultivariateNormal, kl_divergence
    rng = torch.Generator().manual_seed(42)
    q, mean, shift = torch.randn(3, 64, width, generator=rng)
    forecasts = q[:, None].expand(-1, 4, -1)
    dt, dp = factor(forecasts, q), factor(forecasts, mean)
    assert normalized(dt)[1].all() and (torch.linalg.matrix_rank(dp) == 1).all()
    raw = torch.randn(64, width, 4, generator=rng)
    raw[0].zero_()
    for ref in (q, mean):
        torch.testing.assert_close(factor(forecasts+shift[:, None], ref+shift), factor(forecasts, ref))
    torch.testing.assert_close(factor(forecasts, mean), factor(forecasts, q*0+mean))
    a = Gaussian(q, torch.full_like(q, .5**.5), raw)
    b = Gaussian(q+.1*mean, torch.full_like(q, .8), raw)
    torch.testing.assert_close(a.cov[0], torch.eye(width))
    torch.testing.assert_close(a.cov.diagonal(dim1=-2, dim2=-1).sum(-1), torch.full((64,), float(width)))
    x = a.sample(rng)
    p, r = [MultivariateNormal(g.mean, covariance_matrix=g.cov) for g in (a, b)]
    for left, right in [(a.log_prob(x), p.log_prob(x)), (a.entropy(), p.entropy()),
                        (a.kl(b), kl_divergence(p, r))]:
        print(float((left-right).abs().max()))
        torch.testing.assert_close(left, right, atol=1e-4, rtol=0)


if __name__ == '__main__':
    check()
