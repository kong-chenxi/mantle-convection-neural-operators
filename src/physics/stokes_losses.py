# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: neural-operator (`docs/neural_operator.yml`).

import torch


def interp2d_bilinear_batched(
    old_field,
    old_x_coord,
    old_y_coord,
    new_x_coord,
    new_y_coord,
    *,
    mode="clamp",
    eps=1e-12,
):
    """
    Batched bilinear interpolation on a tensor-product grid.
    """
    if old_field.ndim != 3:
        raise ValueError(f"old_field must be [B, Ny_old, Nx_old], got {old_field.shape}")

    B, Ny_old, Nx_old = old_field.shape
    if old_x_coord.shape != (Nx_old,):
        raise ValueError(f"old_x_coord must be [{Nx_old}], got {old_x_coord.shape}")
    if old_y_coord.shape != (Ny_old,):
        raise ValueError(f"old_y_coord must be [{Ny_old}], got {old_y_coord.shape}")

    device = old_field.device
    dtype = old_field.dtype

    old_x = old_x_coord.to(device=device)
    old_y = old_y_coord.to(device=device)
    new_x = new_x_coord.to(device=device)
    new_y = new_y_coord.to(device=device)

    field = old_field

    if old_x.numel() >= 2 and old_x[1] < old_x[0]:
        old_x = torch.flip(old_x, dims=[0])
        field = torch.flip(field, dims=[2])
    if old_y.numel() >= 2 and old_y[1] < old_y[0]:
        old_y = torch.flip(old_y, dims=[0])
        field = torch.flip(field, dims=[1])

    Xt = new_x[None, :].expand(new_y.numel(), new_x.numel())
    Yt = new_y[:, None].expand(new_y.numel(), new_x.numel())

    if mode != "clamp":
        raise NotImplementedError("Only mode='clamp' implemented.")

    Xt = Xt.clamp(min=old_x[0], max=old_x[-1])
    Yt = Yt.clamp(min=old_y[0], max=old_y[-1])

    ix1 = torch.bucketize(Xt, old_x, right=False)
    iy1 = torch.bucketize(Yt, old_y, right=False)

    ix0 = (ix1 - 1).clamp(0, Nx_old - 2)
    iy0 = (iy1 - 1).clamp(0, Ny_old - 2)
    ix1 = ix0 + 1
    iy1 = iy0 + 1

    x0 = old_x[ix0]
    x1 = old_x[ix1]
    y0 = old_y[iy0]
    y1 = old_y[iy1]

    wx = (Xt - x0) / (x1 - x0 + eps)
    wy = (Yt - y0) / (y1 - y0 + eps)

    field_flat = field.reshape(B, Ny_old * Nx_old)

    lin00 = (iy0 * Nx_old + ix0).long()
    lin01 = (iy0 * Nx_old + ix1).long()
    lin10 = (iy1 * Nx_old + ix0).long()
    lin11 = (iy1 * Nx_old + ix1).long()

    lin00_b = lin00.unsqueeze(0).expand(B, -1, -1)
    lin01_b = lin01.unsqueeze(0).expand(B, -1, -1)
    lin10_b = lin10.unsqueeze(0).expand(B, -1, -1)
    lin11_b = lin11.unsqueeze(0).expand(B, -1, -1)

    f00 = torch.take_along_dim(field_flat, lin00_b.reshape(B, -1), dim=1).reshape(B, *lin00.shape)
    f01 = torch.take_along_dim(field_flat, lin01_b.reshape(B, -1), dim=1).reshape(B, *lin00.shape)
    f10 = torch.take_along_dim(field_flat, lin10_b.reshape(B, -1), dim=1).reshape(B, *lin00.shape)
    f11 = torch.take_along_dim(field_flat, lin11_b.reshape(B, -1), dim=1).reshape(B, *lin00.shape)

    wx_b = wx.unsqueeze(0).expand(B, -1, -1)
    wy_b = wy.unsqueeze(0).expand(B, -1, -1)

    f0 = f00 * (1 - wx_b) + f01 * wx_b
    f1 = f10 * (1 - wx_b) + f11 * wx_b
    new_field = f0 * (1 - wy_b) + f1 * wy_b

    return new_field.to(dtype=dtype)


def make_stokes_grid(config, device):
    grid_cfg = config["grid"]

    Nx = grid_cfg["Nx"]
    Ny = grid_cfg["Ny"]
    Lx = grid_cfg.get("Lx", 2.0)
    Ly = grid_cfg.get("Ly", 1.0)

    dx = Lx / (Nx - 1)
    dy = Ly / (Ny - 1)

    grid = {
        "Nx": Nx,
        "Ny": Ny,
        "Lx": Lx,
        "Ly": Ly,
        "dx": dx,
        "dy": dy,
        "x_coord_mesh": torch.linspace(0, Lx, Nx, device=device),
        "y_coord_mesh": torch.linspace(0, Ly, Ny, device=device),
        "x_coord_staggered_p": torch.linspace(dx / 2, Lx - dx / 2, Nx - 1, device=device),
        "y_coord_staggered_p": torch.linspace(dy / 2, Ly - dy / 2, Ny - 1, device=device),
        "x_coord_staggered_ux": torch.linspace(0, Lx, Nx, device=device),
        "y_coord_staggered_ux": torch.linspace(dy / 2, Ly - dy / 2, Ny - 1, device=device),
        "x_coord_staggered_uy": torch.linspace(dx / 2, Lx - dx / 2, Nx - 1, device=device),
        "y_coord_staggered_uy": torch.linspace(0, Ly, Ny, device=device),
    }

    return grid


def formulate_stokes_pino_loss(ux_output, uy_output, p_output, T, config, grid):
    """
    Stokes PINO residual loss.

    Expected returns:
      momentum_loss_x, momentum_loss_y, continuity_loss, fsc_loss,
      normal_loss, pdc_loss
    """
    dx = grid["dx"]
    dy = grid["dy"]
    eta = config["physics"]["eta"]
    Ra = config["physics"]["Ra"]

    x_coord_mesh = grid["x_coord_mesh"]
    y_coord_mesh = grid["y_coord_mesh"]

    ux = interp2d_bilinear_batched(
        ux_output,
        x_coord_mesh,
        y_coord_mesh,
        grid["x_coord_staggered_ux"],
        grid["y_coord_staggered_ux"],
    )
    uy = interp2d_bilinear_batched(
        uy_output,
        x_coord_mesh,
        y_coord_mesh,
        grid["x_coord_staggered_uy"],
        grid["y_coord_staggered_uy"],
    )
    uy = torch.cat([uy, uy[:, :, :1]], dim=2)

    p = interp2d_bilinear_batched(
        p_output,
        x_coord_mesh,
        y_coord_mesh,
        grid["x_coord_staggered_p"],
        grid["y_coord_staggered_p"],
    ) * 100.0
    p = torch.cat([p[:, :, -1:], p], dim=2)

    ux_orginal_pdc_loss=torch.norm(ux[:,:,0]-ux[:,:,-1], p=2, dim=1).mean() # Shape: [batch] -> scalar
    uy_orginal_pdc_loss=torch.norm(uy[:,:,0]-uy[:,:,-1], p=2, dim=1).mean() # Shape: [batch] -> scalar
    p_orginal_pdc_loss=torch.norm(p[:,:,0]-p[:,:,-1], p=2, dim=1).mean() # Shape: [batch] -> scalar

    sqRa = torch.sqrt(torch.tensor(Ra, dtype=torch.float32, device=ux.device))

    continuity_loss_weight = 2.0 / dy
    momentum_x_loss_weight = 2.0
    momentum_y_loss_weight = 3.0
    fsc_loss_weight = 1.0 / (dy * dy)
    normal_loss_weight = 0.1 / dy
    pdc_loss_weight = 1.0 / (dy * dy)

    # Interior Stokes stencils: x momentum (Ny-3)*(Nx-2), y momentum (Ny-2)*(Nx-3).
    d2ux_dx2=((ux[:,1:-1,2:]-2*ux[:,1:-1,1:-1]+ux[:,1:-1,:-2])/(dx*dx)) # Shape: (Ny-3)*(Nx-2)
    d2uy_dx2=((uy[:,1:-1,2:-1]-2*uy[:,1:-1,1:-2]+uy[:,1:-1,:-3])/(dx*dx)) # Shape: (Ny-2)*(Nx-3)
    dp_dx=((p[:,1:-1,2:]-p[:,1:-1,1:-1])/(dx)) # Shape: (Ny-3)*(Nx-2)

    d2ux_dy2=((ux[:,2:,1:-1]-2*ux[:,1:-1,1:-1]+ux[:,:-2,1:-1])/(dy*dy)) # Shape: (Ny-3)*(Nx-2)
    d2uy_dy2=((uy[:,2:,1:-2]-2*uy[:,1:-1,1:-2]+uy[:,:-2,1:-2])/(dy*dy)) # Shape: (Ny-2)*(Nx-3)
    dp_dy=((p[:,1:,2:-1]-p[:,0:-1,2:-1])/(dy)) # Shape: (Ny-2)*(Nx-3)

    buoyancy=((T[:,1:-1,1:-2]+T[:,1:-1,2:-1])/2) # Shape: (Ny-2)*(Nx-3)

    # For the continuity equation, the evaluation mesh is (Ny-1)*(Nx-1)

    dux_dx=(ux[:,:,1:]-ux[:,:,:-1])/(dx) # Shape: (Ny-1)*(Nx-1)
    duy_dy=(uy[:,1:,:-1]-uy[:,:-1,:-1])/(dy) # Shape: (Ny-1)*(Nx-1)

    # Boundary-condition residuals.

    # free slip boundary conditions on the top and bottom boundaries
    vy_top_fsc_loss=torch.norm(uy[:,0,1:], p=2, dim=1).mean() # Shape: [batch] -> scalar
    vy_bottom_fsc_loss=torch.norm(uy[:,-1,1:], p=2, dim=1).mean() # Shape: [batch] -> scalar
    vx_top_fsc_loss=torch.norm(ux[:,0,1:]-ux[:,1,1:], p=2, dim=1).mean() # Shape: [batch] -> scalar
    vx_bottom_fsc_loss=torch.norm(ux[:,-1,1:]-ux[:,-2,1:], p=2, dim=1).mean() # Shape: [batch] -> scalar

    # Normal boundary conditions of the pressure
    # p_ghost_node_loss=torch.norm(p[:,0,:]-p[:,1,:], p=2, dim=1).mean() # those nodal values are not included in the stencils, set to be zero
    p_normal_loss=torch.abs(p[:,0,1]).mean() # Shape: [batch] -> scalar

    # periodic boundary conditions on the left and right boundaries

    vx_side_pdc_loss=torch.norm(ux[:,:,0]-ux[:,:,-1], p=2, dim=1).mean() # Shape: [batch] -> scalar
    vy_side_pdc_loss=torch.norm(uy[:,:,0]-uy[:,:,-1], p=2, dim=1).mean() # Shape: [batch] -> scalar
    p_side_pdc_loss=torch.norm(p[:,:,0]-p[:,:,-1], p=2, dim=1).mean() # Shape: [batch] -> scalar

    d2ux_dx2_right_pdc=(ux[:,1:-1,1]-2*ux[:,1:-1,0]+ux[:,1:-1,-2])/(dx*dx) # Shape: (Ny-3)
    d2ux_dy2_right_pdc=(ux[:,2:,-1]-2*ux[:,1:-1,-1]+ux[:,:-2,-1])/(dy*dy) # Shape: (Ny-3)
    dp_dx_right_pdc=(p[:,1:-1,1]-p[:,1:-1,-1])/(dx) # Shape: (Ny-3)

    d2uy_dx2_left_pdc=(uy[:,1:-1,1]-2*uy[:,1:-1,0]+uy[:,1:-1,-2])/(dx*dx) # Shape: (Ny-2)
    d2uy_dx2_right_pdc=(uy[:,1:-1,0]-2*uy[:,1:-1,-2]+uy[:,1:-1,-3])/(dx*dx) # Shape: (Ny-2)
    d2uy_dy2_left_pdc=(uy[:,2:,0]-2*uy[:,1:-1,0]+uy[:,:-2,0])/(dy*dy) # Shape: (Ny-2)
    d2uy_dy2_right_pdc=(uy[:,2:,-2]-2*uy[:,1:-1,-2]+uy[:,:-2,-2])/(dy*dy) # Shape: (Ny-2)
    dp_dy_left_pdc=(p[:,1:,1]-p[:,0:-1,1])/(dy) # Shape: (Ny-2)
    dp_dy_right_pdc=(p[:,1:,-1]-p[:,0:-1,-1])/(dy) # Shape: (Ny-2)
    buoyancy_left_pdc=(T[:,1:-1,0]+T[:,1:-1,1])/(2) # Shape: (Ny-2)
    buoyancy_right_pdc=(T[:,1:-1,-2]+T[:,1:-1,-1])/(2) # Shape: (Ny-2)


    d2ux_dx2_full=torch.cat((d2ux_dx2,d2ux_dx2_right_pdc.unsqueeze(2)),dim=2) #[batch, Ny-3, Nx-1]
    d2ux_dy2_full=torch.cat((d2ux_dy2,d2ux_dy2_right_pdc.unsqueeze(2)),dim=2) #[batch, Ny-3, Nx-1]
    dp_dx_full=torch.cat((dp_dx,dp_dx_right_pdc.unsqueeze(2)),dim=2) #[batch, Ny-3, Nx-1]

    d2uy_dx2_full=torch.cat((d2uy_dx2_left_pdc.unsqueeze(2),d2uy_dx2,d2uy_dx2_right_pdc.unsqueeze(2)),dim=2) #[batch, Ny-2, Nx-1]
    d2uy_dy2_full=torch.cat((d2uy_dy2_left_pdc.unsqueeze(2),d2uy_dy2,d2uy_dy2_right_pdc.unsqueeze(2)),dim=2) #[batch, Ny-2, Nx-1]
    dp_dy_full=torch.cat((dp_dy_left_pdc.unsqueeze(2),dp_dy,dp_dy_right_pdc.unsqueeze(2)),dim=2) #[batch, Ny-2, Nx-1]
    buoyancy_full=torch.cat((buoyancy_left_pdc.unsqueeze(2),buoyancy,buoyancy_right_pdc.unsqueeze(2)),dim=2) #[batch, Ny-2, Nx-1]

    # Weighted residual loss.
    vx_normal_loss=torch.abs(ux[:,0,0]).mean() # Shape: [batch] -> scalar
    momentum_loss_y=torch.norm((eta*(d2uy_dx2_full+d2uy_dy2_full)-dp_dy_full+(buoyancy_full-0.5)*sqRa), p=2, dim=(1, 2)).mean()*momentum_y_loss_weight # (Ny-2)(Nx-1) constraints
    momentum_loss_x=torch.norm((eta*(d2ux_dx2_full+d2ux_dy2_full)-dp_dx_full), p=2, dim=(1, 2)).mean()*momentum_x_loss_weight # (Ny-3)(Nx-1) constraints
    continuity_loss=torch.norm((dux_dx+duy_dy), p=2, dim=(1, 2)).mean()*continuity_loss_weight # (Ny-1)(Nx-1) constraints
    fsc_loss=(vy_top_fsc_loss+vy_bottom_fsc_loss+vx_top_fsc_loss+vx_bottom_fsc_loss)*fsc_loss_weight # 4(Nx-1) constraints
    normal_loss=(vx_normal_loss+p_normal_loss)*normal_loss_weight # 1 constraint
    pdc_loss=(vx_side_pdc_loss+vy_side_pdc_loss+p_side_pdc_loss)*pdc_loss_weight + (ux_orginal_pdc_loss+uy_orginal_pdc_loss+p_orginal_pdc_loss)*pdc_loss_weight # (Ny-1)+Ny+(Ny-1) constraints

    return momentum_loss_x,momentum_loss_y,continuity_loss,fsc_loss,normal_loss,pdc_loss
