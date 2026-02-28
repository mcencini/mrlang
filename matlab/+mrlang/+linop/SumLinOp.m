classdef SumLinOp < mrlang.linop.LinOp
    %SUMLINOP Sum of two linear operators.
    %   SumLinOp represents C = A + B such that C(x) = A(x) + B(x)
    %   and C'(x) = A'(x) + B'(x).
    %
    %   This class is created automatically by LinOp.plus.

    properties (SetAccess = private)
        Left    % Left operator A
        Right   % Right operator B
    end

    methods
        function obj = SumLinOp(left, right)
            %SUMLINOP Construct a sum C = left + right.
            obj.Left = left;
            obj.Right = right;
        end

        function y = forward(obj, x)
            y = obj.Left.forward(x) + obj.Right.forward(x);
        end

        function y = adjoint(obj, x)
            y = obj.Left.adjoint(x) + obj.Right.adjoint(x);
        end
    end
end
