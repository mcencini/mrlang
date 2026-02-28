classdef (Abstract) LinOp
    %LINOP Abstract base class for linear operators.
    %   LinOp defines the interface for linear operators supporting
    %   forward, adjoint, and normal (A'*A) operations, as well as
    %   operator algebra (composition via *, addition via +, adjoint
    %   via the H property).
    %
    %   Subclasses must implement forward() and adjoint().
    %
    %   Example:
    %       A = mrlang.linop.Identity();
    %       y = A.forward(x);
    %       x = A.adjoint(y);

    properties (Dependent, SetAccess = private)
        H   % Adjoint operator (returns an AdjointLinOp)
    end

    methods (Abstract)
        y = forward(obj, x)
        %FORWARD Apply the forward linear operator.
        %   y = forward(obj, x) computes y = A * x.

        y = adjoint(obj, x)
        %ADJOINT Apply the adjoint linear operator.
        %   y = adjoint(obj, x) computes y = A' * x.
    end

    methods
        function y = normal(obj, x)
            %NORMAL Apply the normal operator A'*A.
            %   y = normal(obj, x) computes y = A' * (A * x).
            %   Override in subclasses for efficient implementations.
            y = obj.adjoint(obj.forward(x));
        end

        function op = get.H(obj)
            %GET.H Return the adjoint operator.
            op = mrlang.linop.AdjointLinOp(obj);
        end

        function op = mtimes(a, b)
            %MTIMES Compose two operators or scale an operator.
            %   C = A * B returns a ComposeLinOp such that C(x) = A(B(x)).
            %   C = alpha * A returns a ScaledLinOp such that C(x) = alpha * A(x).
            if isnumeric(a)
                op = mrlang.linop.ScaledLinOp(a, b);
            elseif isnumeric(b)
                op = mrlang.linop.ScaledLinOp(b, a);
            else
                op = mrlang.linop.ComposeLinOp(a, b);
            end
        end

        function op = plus(a, b)
            %PLUS Sum two linear operators.
            %   C = A + B returns a SumLinOp such that C(x) = A(x) + B(x).
            op = mrlang.linop.SumLinOp(a, b);
        end
    end
end
