classdef AdjointLinOp < mrlang.linop.LinOp
    %ADJOINTLINOP Adjoint wrapper for a linear operator.
    %   AdjointLinOp wraps an existing LinOp so that forward and adjoint
    %   are swapped: forward(x) calls the original adjoint, and vice versa.
    %
    %   This class is returned by the H property of LinOp and should not
    %   normally be constructed directly.

    properties (SetAccess = private)
        Op  % The wrapped linear operator
    end

    methods
        function obj = AdjointLinOp(op)
            %ADJOINTLINOP Construct an adjoint wrapper.
            %   obj = AdjointLinOp(op) wraps op so forward/adjoint are swapped.
            obj.Op = op;
        end

        function y = forward(obj, x)
            y = obj.Op.adjoint(x);
        end

        function y = adjoint(obj, x)
            y = obj.Op.forward(x);
        end

        function y = normal(obj, x)
            y = obj.Op.forward(obj.Op.adjoint(x));
        end

        function op = get.H(obj)
            op = obj.Op;
        end
    end
end
