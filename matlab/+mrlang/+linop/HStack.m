classdef HStack < mrlang.linop.LinOp
    %HSTACK Horizontal stacking of linear operators.
    %   HStack represents the block-row operator [A1, A2, ...] such that
    %   forward sums operator outputs:
    %       y = A1(x1) + A2(x2) + ...
    %   and the adjoint concatenates:
    %       x = [A1'(y); A2'(y); ...]
    %
    %   The input x is split along the specified dimension according to
    %   the provided split sizes.
    %
    %   Supports gpuArray inputs transparently.
    %
    %   Example:
    %       H = mrlang.linop.HStack({A1, A2}, 'splits', [64, 64]);
    %       y = H.forward(x);   % y = A1(x1) + A2(x2)

    properties (SetAccess = private)
        Ops     % Cell array of linear operators
        Splits  % Split sizes along the stacking dimension
        Dim     % Split/concatenation dimension
    end

    methods
        function obj = HStack(ops, options)
            %HSTACK Construct a horizontal stack of operators.
            %   obj = HStack({A1, A2, ...}, 'splits', s) stacks operators
            %   horizontally with input split sizes s along dim (default 1).
            arguments
                ops (1,:) cell
                options.splits (1,:) { mustBePositive, mustBeInteger } = []
                options.dim (1,1) { mustBePositive, mustBeInteger } = 1
            end
            obj.Ops = ops;
            obj.Splits = options.splits;
            obj.Dim = options.dim;
        end

        function y = forward(obj, x)
            splits = obj.getSplits(x);
            idx = 0;
            y = [];
            for k = 1:numel(obj.Ops)
                xk = obj.sliceAlongDim(x, obj.Dim, idx+1, idx+splits(k));
                yk = obj.Ops{k}.forward(xk);
                if isempty(y)
                    y = yk;
                else
                    y = y + yk;
                end
                idx = idx + splits(k);
            end
        end

        function y = adjoint(obj, x)
            parts = cell(1, numel(obj.Ops));
            for k = 1:numel(obj.Ops)
                parts{k} = obj.Ops{k}.adjoint(x);
            end
            y = cat(obj.Dim, parts{:});
        end
    end

    methods (Access = private)
        function s = getSplits(obj, x)
            if ~isempty(obj.Splits)
                s = obj.Splits;
            else
                total = size(x, obj.Dim);
                n = numel(obj.Ops);
                s = repmat(floor(total / n), 1, n);
                s(end) = total - sum(s(1:end-1));
            end
        end

        function s = sliceAlongDim(~, x, dim, lo, hi)
            idx = repmat({':'}, 1, max(ndims(x), dim));
            idx{dim} = lo:hi;
            s = x(idx{:});
        end
    end
end
