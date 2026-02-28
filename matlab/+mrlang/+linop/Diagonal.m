classdef Diagonal < mrlang.linop.LinOp
    %DIAGONAL Element-wise diagonal linear operator.
    %   Diagonal implements D(x) = d .* x where d is a stored vector
    %   or array. The adjoint is D'(x) = conj(d) .* x.
    %
    %   Supports gpuArray inputs transparently.
    %
    %   Example:
    %       d = randn(128, 1);
    %       D = mrlang.linop.Diagonal(d);
    %       y = D.forward(x);  % y = d .* x

    properties (SetAccess = private)
        Weights     % Diagonal elements (vector or array)
    end

    methods
        function obj = Diagonal(d)
            %DIAGONAL Construct a diagonal operator with elements d.
            %   obj = Diagonal(d) creates D such that D(x) = d .* x.
            arguments
                d { mustBeNumeric }
            end
            obj.Weights = d;
        end

        function y = forward(obj, x)
            y = obj.Weights .* x;
        end

        function y = adjoint(obj, x)
            y = conj(obj.Weights) .* x;
        end

        function y = normal(obj, x)
            y = abs(obj.Weights).^2 .* x;
        end
    end
end
