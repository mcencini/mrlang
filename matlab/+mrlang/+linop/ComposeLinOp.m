classdef ComposeLinOp < mrlang.linop.LinOp
    %COMPOSELINOP Composition of two linear operators.
    %   ComposeLinOp represents C = A * B such that C(x) = A(B(x))
    %   and C'(x) = B'(A'(x)).
    %
    %   This class is created automatically by LinOp.mtimes.

    properties (SetAccess = private)
        Left    % Left operator A
        Right   % Right operator B
    end

    methods
        function obj = ComposeLinOp(left, right)
            %COMPOSELINOP Construct a composition C = left * right.
            obj.Left = left;
            obj.Right = right;
        end

        function y = forward(obj, x)
            y = obj.Left.forward(obj.Right.forward(x));
        end

        function y = adjoint(obj, x)
            y = obj.Right.adjoint(obj.Left.adjoint(x));
        end
    end
end
