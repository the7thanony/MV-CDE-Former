import torch
import torch.nn as nn
import torchcde


class CDEFunc(nn.Module):
    def __init__(self, hidden_dim, input_dim, mid_dim=128):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, mid_dim),
            nn.GELU(),
            nn.LayerNorm(mid_dim),
            nn.Linear(mid_dim, mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, hidden_dim * input_dim)
        )

    def forward(self, t, z):
        out = self.net(z)
        out = out.view(z.size(0), self.hidden_dim, self.input_dim)
        return out


class NeuralCDE(nn.Module):
    def __init__(self,
                 input_dim=256,
                 hidden_dim=256,
                 output_dim=256,
                 resample_steps=20,
                 solver_method='rk4',
                 use_adjoint=False):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.resample_steps = int(resample_steps)
        self.solver_method = solver_method
        self.use_adjoint = use_adjoint

        self.initial = nn.Linear(input_dim, hidden_dim)
        self.func = CDEFunc(hidden_dim=hidden_dim, input_dim=input_dim)
        self.readout = nn.Linear(hidden_dim, output_dim)

    @staticmethod
    def _resample_batch(X, times, mask, S, device=None):
        B, T, D = X.shape
        device = device if device is not None else X.device
        t_grid = torch.linspace(0.0, 1.0, steps=S, device=device)
        X_res = torch.zeros(B, S, D, device=device)
        mask_res = torch.zeros(B, S, dtype=torch.bool, device=device)

        for b in range(B):
            mask_b = mask[b].to(device)
            valid_idx = torch.nonzero(mask_b, as_tuple=False).squeeze(1)
            if valid_idx.numel() == 0:
                continue
            t_b = times[b, valid_idx].to(device)
            x_b = X[b, valid_idx, :].to(device)
            t_b, order = torch.sort(t_b)
            x_b = x_b[order]
            if t_b.numel() == 1:
                t_b = torch.tensor([0.0, 1.0], device=device)
                x_b = x_b.repeat(2, 1)
            else:
                max_t = t_b.max()
                t_b = t_b / (max_t + 1e-8)

            L = t_b.shape[0]
            inds = torch.searchsorted(t_b, t_grid)
            left = (inds - 1).clamp(min=0, max=max(0, L - 1))
            right = inds.clamp(min=0, max=max(0, L - 1))
            t_left = t_b[left]
            t_right = t_b[right]
            denom = (t_right - t_left)
            alpha = torch.zeros_like(t_grid, device=device)
            non_zero = denom.abs() > 1e-8
            if non_zero.any():
                alpha[non_zero] = (t_grid[non_zero] - t_left[non_zero]) / denom[non_zero]
            x_left = x_b[left, :]
            x_right = x_b[right, :]
            alpha = alpha.unsqueeze(1)
            x_s = (1.0 - alpha) * x_left + alpha * x_right
            X_res[b] = x_s
            nearest_inds = torch.clamp(torch.round((t_b * (S - 1))).long(), 0, S - 1)
            mask_res[b, nearest_inds] = True

        return X_res, t_grid, mask_res

    def forward(self, X, times, mask=None, return_traj=False):
        device = X.device
        B, T, D = X.shape
        assert D == self.input_dim, f"Expected input_dim {self.input_dim} but got {D}"

        if mask is None:
            mask = torch.ones(B, T, dtype=torch.bool, device=device)
        else:
            mask = mask.to(device)

        S = max(4, int(self.resample_steps))
        X_resampled, t_grid, mask_resampled = self._resample_batch(X, times, mask, S, device=device) 

        coeffs = torchcde.linear_interpolation_coeffs(X_resampled)  
        X_interp = torchcde.LinearInterpolation(coeffs, t_grid)

        x0 = X_resampled[:, 0, :]           
        z0 = self.initial(x0)               

        if self.use_adjoint:
            z_out = torchcde.cdeint_adjoint(
                X=X_interp, z0=z0, func=self.func, t=t_grid, method=self.solver_method,
                adjoint_params=tuple(self.parameters())
            )
        else:
            z_out = torchcde.cdeint(
                X=X_interp, z0=z0, func=self.func, t=t_grid, method=self.solver_method,
                adjoint_params=tuple(self.parameters())
            )

        if isinstance(z_out, torch.Tensor):
            if z_out.dim() == 3:
                if z_out.shape[0] == S and z_out.shape[1] == B:
                    z_traj = z_out.permute(1, 0, 2)  
                elif z_out.shape[0] == B and z_out.shape[1] == S:
                    z_traj = z_out
                else:
                    if z_out.shape[-1] == self.hidden_dim:
                        cand = z_out.permute(1, 0, 2)
                        if cand.shape[0] == B and cand.shape[1] == S:
                            z_traj = cand
                        else:
                            z_traj = z_out.reshape(B, S, self.hidden_dim)
                    else:
                        raise RuntimeError(f"Unexpected z_out shape from torchcde: {z_out.shape}")
            else:
                raise RuntimeError(f"Unexpected z_out ndim from torchcde: {z_out.dim()}")
        else:
            z_out = torch.tensor(z_out)
            z_traj = z_out.permute(1, 0, 2)

        read = self.readout(z_traj)  

        if return_traj:
            return read, mask_resampled  

        final = read[:, -1, :]  
        return final

if __name__ == "__main__":
    B, T, D = 2, 5, 256
    X = torch.randn(B, T, D)
    times = torch.tensor([[0., 6., 12., 24., 36.],
                          [0., 6., 12., 18., 24.]], dtype=torch.float32)
    # masks
    mask = torch.tensor([[1, 1, 1, 1, 1],
                         [1, 1, 1, 1, 1]], dtype=torch.bool)

    model = NeuralCDE(input_dim=D, hidden_dim=256, output_dim=256, resample_steps=20, solver_method='rk4', use_adjoint=False)
    out = model(X, times, mask)  
    print("Input shape :", X.shape)
    print("Output shape:", out.shape)

    traj, mask_res = model(X, times, mask, return_traj=True)
    print("Trajectory shape:", traj.shape)  
    print("Resampled mask shape:", mask_res.shape)  
    print("Sample 0 masked indices (True = original visit approx):", torch.nonzero(mask_res[0]).squeeze(1).tolist())
