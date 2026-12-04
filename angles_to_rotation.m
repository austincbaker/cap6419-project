function R = angles_to_rotation(angles)
% Extrinsic X, Y, Z Euler angles in degrees, for column vectors.
c = cosd(angles);
s = sind(angles);
Rx = [1, 0, 0; 0, c(1), -s(1); 0, s(1), c(1)];
Ry = [c(2), 0, s(2); 0, 1, 0; -s(2), 0, c(2)];
Rz = [c(3), -s(3), 0; s(3), c(3), 0; 0, 0, 1];
R = Rz * Ry * Rx;
end
