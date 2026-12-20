"""Circular-section 3D beam stiffness and local-to-global coordinate transformations."""

import torch


def rotation(v, k, theta):
    """
    vmap-compatible rotation function
    """
    # Ensure proper dtype and device propagation
    device = v.device if isinstance(v, torch.Tensor) else k.device
    dtype = v.dtype if isinstance(v, torch.Tensor) else k.dtype

    # Normalize rotation axis with proper epsilon for dtype
    eps = torch.tensor(1e-12, device=device, dtype=dtype)
    k_norm = torch.norm(k, dim=-1, keepdim=True)
    k = k / (k_norm + eps)

    # Rodrigues' rotation formula
    cos_theta = torch.cos(theta)
    sin_theta = torch.sin(theta)

    term1 = v * cos_theta.unsqueeze(-1)
    term2 = torch.linalg.cross(k, v) * sin_theta.unsqueeze(-1)
    dot_kv = torch.sum(k * v, dim=-1, keepdim=True)
    term3 = k * dot_kv * (1 - cos_theta.unsqueeze(-1))

    return term1 + term2 + term3


class Beam:
    def __init__(self, node_coordinates, radius, young_modulus, shear_modulus,
                 poisson_ratio, beta_a, beta_b, device="cpu", dtype=torch.float32):
        self.device = device
        self.dtype = dtype
        self.node_coordinates = node_coordinates.to(device=device, dtype=dtype)
        self.radius = torch.as_tensor(radius, device=device, dtype=dtype)
        self.young_modulus = torch.as_tensor(young_modulus, device=device, dtype=dtype)
        self.shear_modulus = torch.as_tensor(shear_modulus, device=device, dtype=dtype)
        self.poisson_ratio = torch.as_tensor(poisson_ratio, device=device, dtype=dtype)
        self.beta_a = torch.as_tensor(beta_a, device=device, dtype=dtype)
        self.beta_b = torch.as_tensor(beta_b, device=device, dtype=dtype)

    def get_element_stiffness_matrix(self):
        """vmap-compatible stiffness matrix without any in-place operations"""
        # Compute geometric properties
        delta = self.node_coordinates[1] - self.node_coordinates[0]
        length = torch.norm(delta)

        # Use proper epsilon for numerical stability
        eps = torch.tensor(1e-12, device=self.device, dtype=self.dtype)
        safe_length = torch.maximum(length, eps)

        area = torch.pi * self.radius ** 2
        I = torch.pi * self.radius ** 4 / 4
        J = torch.pi * self.radius ** 4 / 2

        # Stiffness components
        S_u = self.young_modulus * area / safe_length
        S_v = 12 * self.young_modulus * I / safe_length ** 3
        S_vb = 6 * self.young_modulus * I / safe_length ** 2
        S_theta = 4 * self.young_modulus * I / safe_length
        S_thetac = 2 * self.young_modulus * I / safe_length
        S_Tr = self.shear_modulus * J / safe_length

        # Build stiffness matrix from scratch without in-place operations
        K = torch.zeros(12, 12, dtype=self.dtype, device=self.device)

        # Define all non-zero entries
        entries = [
            # Axial stiffness
            (0, 0, S_u), (6, 6, S_u), (0, 6, -S_u), (6, 0, -S_u),

            # Bending in y-direction
            (1, 1, S_v), (7, 7, S_v), (1, 7, -S_v), (7, 1, -S_v),
            (1, 5, S_vb), (5, 1, S_vb), (1, 11, S_vb), (11, 1, S_vb),
            (5, 7, -S_vb), (7, 5, -S_vb), (7, 11, -S_vb), (11, 7, -S_vb),
            (5, 5, S_theta), (11, 11, S_theta), (5, 11, S_thetac), (11, 5, S_thetac),

            # Bending in z-direction
            (2, 2, S_v), (8, 8, S_v), (2, 8, -S_v), (8, 2, -S_v),
            (2, 4, -S_vb), (4, 2, -S_vb), (2, 10, -S_vb), (10, 2, -S_vb),
            (4, 8, S_vb), (8, 4, S_vb), (8, 10, S_vb), (10, 8, S_vb),
            (4, 4, S_theta), (10, 10, S_theta), (4, 10, S_thetac), (10, 4, S_thetac),

            # Torsional stiffness
            (3, 3, S_Tr), (9, 9, S_Tr), (3, 9, -S_Tr), (9, 3, -S_Tr)
        ]

        # Create new matrix with all entries - vmap compatible
        for i, j, val in entries:
            # Create boolean masks for positions
            row_mask = torch.arange(12, device=self.device).unsqueeze(1) == i
            col_mask = torch.arange(12, device=self.device).unsqueeze(0) == j
            pos_mask = row_mask & col_mask

            # Use torch.where to set values
            K = torch.where(pos_mask, val, K)

        return K

    def system_transform(self):
        """
        vmap-compatible transformation matrix with proper right-handed coordinate system
        """
        # Element vector and length
        delta = self.node_coordinates[1] - self.node_coordinates[0]
        length = torch.norm(delta)

        # Safe operations for vmap with proper epsilon
        eps = torch.tensor(1e-12, device=self.device, dtype=self.dtype)
        safe_length = torch.maximum(length, eps)
        local_x = delta / safe_length

        # Reference vectors with proper device and dtype
        global_z = torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=self.dtype)
        global_y = torch.tensor([0.0, 1.0, 0.0], device=self.device, dtype=self.dtype)

        # Choose reference vector based on dot product
        dot_with_z = torch.abs(torch.dot(local_x, global_z))
        use_z_ref = dot_with_z < 0.8

        reference_vec = torch.where(
            use_z_ref.unsqueeze(-1),
            global_z,
            global_y
        )

        # Compute local y-axis - ensure right-handed coordinate system
        # For right-handed: z = x × y
        local_y = torch.linalg.cross(reference_vec, local_x)
        local_y_norm = torch.norm(local_y)

        # Handle degenerate cases
        safe_y_norm = torch.maximum(local_y_norm, eps)
        local_y = local_y / safe_y_norm

        # Alternative reference for degenerate cases
        needs_alt_ref = local_y_norm < 1e-8

        alt_ref = torch.where(
            (torch.abs(torch.dot(local_x, global_z)) > 0.9).unsqueeze(-1),
            torch.tensor([1.0, 0.0, 0.0], device=self.device, dtype=self.dtype),
            torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=self.dtype)
        )

        local_y_alt = torch.linalg.cross(alt_ref, local_x)
        local_y_alt_norm = torch.norm(local_y_alt)
        safe_y_alt_norm = torch.maximum(local_y_alt_norm, eps)
        local_y_alt = local_y_alt / safe_y_alt_norm

        # Final y-axis selection
        local_y = torch.where(
            needs_alt_ref.unsqueeze(-1),
            local_y_alt,
            local_y
        )

        # Local z-axis - ensure right-handed coordinate system: z = x × y
        local_z = torch.linalg.cross(local_x, local_y)
        local_z_norm = torch.norm(local_z)
        safe_z_norm = torch.maximum(local_z_norm, eps)
        local_z = local_z / safe_z_norm

        # Apply the section rotation about the beam axis.
        beta_nonzero = torch.abs(self.beta_a) > 1e-8

        local_y_rotated = rotation(local_y, local_x, self.beta_a)
        local_y_rotated_norm = torch.norm(local_y_rotated)
        safe_y_rot_norm = torch.maximum(local_y_rotated_norm, eps)
        local_y_rotated = local_y_rotated / safe_y_rot_norm

        local_z_recomputed = torch.linalg.cross(local_x, local_y_rotated)
        local_z_recomputed_norm = torch.norm(local_z_recomputed)
        safe_z_recomp_norm = torch.maximum(local_z_recomputed_norm, eps)
        local_z_recomputed = local_z_recomputed / safe_z_recomp_norm


        local_y_final = torch.where(
            beta_nonzero.unsqueeze(-1),
            local_y_rotated,
            local_y
        )
        local_z_final = torch.where(
            beta_nonzero.unsqueeze(-1),
            local_z_recomputed,
            local_z
        )

        # Build transformation matrix for single node (3x3)
        # Each column is a basis vector: [x, y, z]
        Lambda_node = torch.stack([local_x, local_y_final, local_z_final], dim=1)

        pattern = torch.eye(4, device=self.device, dtype=self.dtype)
        Lambda = torch.kron(pattern, Lambda_node)

        return Lambda
