classdef Identity < mrlang.linop.LinOp
    %IDENTITY Identity linear operator.
    %   Identity implements the identity mapping I(x) = x.
    %   Both forward and adjoint return the input unchanged.
    %
    %   Example:
    %       I = mrlang.linop.Identity();
    %       y = I.forward(x);  % y == x

    methods
        function obj = Identity()
            %IDENTITY Construct an identity operator.
        end

        function y = forward(~, x)
            y = x;
        end

        function y = adjoint(~, x)
            y = x;
        end

        function y = normal(~, x)
            y = x;
        end
    end
end
