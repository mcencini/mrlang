classdef ScaledLinOp < mrlang.linop.LinOp
    %SCALEDLINOP Scalar-scaled linear operator.
    %   ScaledLinOp represents C = alpha * A such that C(x) = alpha * A(x)
    %   and C'(x) = conj(alpha) * A'(x).
    %
    %   This class is created automatically by LinOp.mtimes when one
    %   operand is numeric.

    properties (SetAccess = private)
        Alpha   % Scalar scaling factor
        Op      % Wrapped linear operator
    end

    methods
        function obj = ScaledLinOp(alpha, op)
            %SCALEDLINOP Construct a scaled operator C = alpha * op.
            obj.Alpha = alpha;
            obj.Op = op;
        end

        function y = forward(obj, x)
            y = obj.Alpha .* obj.Op.forward(x);
        end

        function y = adjoint(obj, x)
            y = conj(obj.Alpha) .* obj.Op.adjoint(x);
        end

        function y = normal(obj, x)
            y = abs(obj.Alpha)^2 .* obj.Op.normal(x);
        end
    end
end
