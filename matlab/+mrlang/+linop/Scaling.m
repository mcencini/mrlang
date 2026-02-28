classdef Scaling < mrlang.linop.LinOp
    %SCALING Uniform scalar scaling operator.
    %   Scaling implements S(x) = alpha * x where alpha is a scalar.
    %   The adjoint is S'(x) = conj(alpha) * x.
    %
    %   Example:
    %       S = mrlang.linop.Scaling(2.0);
    %       y = S.forward(x);  % y = 2 * x

    properties (SetAccess = private)
        Alpha   % Scaling factor (scalar, real or complex)
    end

    methods
        function obj = Scaling(alpha)
            %SCALING Construct a uniform scaling operator.
            %   obj = Scaling(alpha) creates S such that S(x) = alpha * x.
            arguments
                alpha (1,1) { mustBeNumeric }
            end
            obj.Alpha = alpha;
        end

        function y = forward(obj, x)
            y = obj.Alpha .* x;
        end

        function y = adjoint(obj, x)
            y = conj(obj.Alpha) .* x;
        end

        function y = normal(obj, x)
            y = abs(obj.Alpha)^2 .* x;
        end
    end
end
