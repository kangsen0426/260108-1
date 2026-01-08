function [model] = train_xgb(X_train, y_train, paramters)
%%  Function inputs:
%  x_train:        matrix of inputs for the training set
%  y_train:        vetor of labels/values for the test set
%  params :        structure of learning parameters

%%  Function output:
%  model: a structure containing:
%  iters_optimal; % number of iterations performs by xgboost (final model)
%  h_booster_ptr; % pointer to the final model
%  params;        % model parameters (just for info)
%  missing;       % value considered "missing"

% %%  加载 xgboost 库
% loadlibrary('xgboost')
% max_num_iters=paramters.maxiter;
% 
% %%  设置参数
% missing = single(NaN);          % 设置该值被视为"缺失"
% iters_optimal = max_num_iters;  % 最大迭代次数
% 
% %%  设置xgboost的相关参数
% if isempty(paramters)
%     params.booster           = 'gbtree';
%     % params.objective         = 'binary:logistic';
%     params.objective         = 'reg:linear';
%     params.max_depth         = 5;
%     params.eta               = 0.1;
%     params.min_child_weight  = 1;
%     params.subsample         = 0.9;
%     params.colsample_bytree  = 1;
%     params.num_parallel_tree = 1;
% else
%     params.booster   =paramters.train_booster;
%     % params.objective         = 'binary:logistic';
%     params.objective    = paramters.objective;
%     params.max_depth         = paramters.depth_max;
%     params.eta               = paramters.learn_rate;
%     params.min_child_weight  = paramters.min_child;
%     params.subsample         = paramters.subsample;
%     params.colsample_bytree  = paramters.colsample_bytree;
%     params.num_parallel_tree = paramters.num_parallel_tree;   
% end
% 
% %%  将属性转换为全局属性
% param_fields = fields(params);
% for i = 1 : length(param_fields)
%     eval(['params.' param_fields{i} ' = num2str(params.' param_fields{i} ');'])
% end
% 
% %%  得到输入数据相关属性
% rows = uint64(size(X_train, 1));  % 输入数据的行 样本数
% cols = uint64(size(X_train, 2));  % 输入数据的列 特征数
% X_train = X_train';
% 
% %%  创建相关指针
% p_train_ptr = libpointer('singlePtr', single(X_train));
% t_train_ptr = libpointer('singlePtr', single(y_train));
% 
% h_train_ptr = libpointer;
% h_train_ptr_ptr = libpointer('voidPtrPtr', h_train_ptr);
% 
% %%  处理输入特征
% calllib('xgboost', 'XGDMatrixCreateFromMat', p_train_ptr, rows, cols, missing, h_train_ptr_ptr);
% 
% %%  处理标签
% labelStr = 'label';
% calllib('xgboost', 'XGDMatrixSetFloatInfo', h_train_ptr, labelStr, t_train_ptr, rows);
% 
% %%  建立集成器并设置参数
% h_booster_ptr = libpointer;
% h_booster_ptr_ptr = libpointer('voidPtrPtr', h_booster_ptr);
% calllib('xgboost', 'XGBoosterCreate', h_train_ptr_ptr, uint64(1), h_booster_ptr_ptr);
% 
% for i = 1 : length(param_fields)
%     eval(['calllib(''xgboost'', ''XGBoosterSetParam'', h_booster_ptr, ''' param_fields{i} ''', ''' eval(['params.' param_fields{i}]) ''');'])
% end
% 
% %%  最终模型
% for iter = 0 : iters_optimal
%     calllib('xgboost', 'XGBoosterUpdateOneIter', h_booster_ptr, int32(iter), h_train_ptr);
% end
% model_filename = 'xgb_model.model';
% calllib('xgboost', 'XGBoosterSaveModel', h_booster_ptr, model_filename);
% 
% %%  将模型参数保存到 model
% % model                = struct;
% model.iters_optimal  = iters_optimal;  % 最大迭代次数
% model.h_booster_ptr  = h_booster_ptr;  % 指向最终模型的指针
% model.params         = params;         % 相关参数
% model.missing        = missing;        % 缺失值
% model.model_file = model_filename;   
% calllib('xgboost', 'XGBoosterSaveModel', h_booster_ptr, 'xgb_model.model');

%***********************************************************************************************

%% 加载 xgboost 库
if ~libisloaded('xgboost')
    loadlibrary('xgboost');
end

max_num_iters = paramters.maxiter;

%% 设置参数
missing = single(NaN);          
iters_optimal = max_num_iters;  

%% 设置xgboost参数
if isempty(paramters)
    params.booster           = 'gbtree';
    params.objective         = 'reg:linear';
    params.max_depth         = 5;
    params.eta               = 0.1;
    params.min_child_weight  = 1;
    params.subsample         = 0.9;
    params.colsample_bytree  = 1;
    params.num_parallel_tree = 1;
else
    params.booster           = paramters.train_booster;
    params.objective         = paramters.objective;
    params.max_depth         = paramters.depth_max;
    params.eta               = paramters.learn_rate;
    params.min_child_weight  = paramters.min_child;
    params.subsample         = paramters.subsample;
    params.colsample_bytree  = paramters.colsample_bytree;
    params.num_parallel_tree = paramters.num_parallel_tree;   
end

% 转为字符串（XGBoost接口要求）
param_fields = fields(params);
for i = 1 : length(param_fields)
    params.(param_fields{i}) = num2str(params.(param_fields{i}));
end

%% 创建训练集 DMatrix
rows = uint64(size(X_train, 1));  
cols = uint64(size(X_train, 2));  
X_train = X_train'; 

p_train_ptr = libpointer('singlePtr', single(X_train));
t_train_ptr = libpointer('singlePtr', single(y_train));
h_train_ptr = libpointer;
h_train_ptr_ptr = libpointer('voidPtrPtr', h_train_ptr);
calllib('xgboost', 'XGDMatrixCreateFromMat', p_train_ptr, rows, cols, missing, h_train_ptr_ptr);
calllib('xgboost', 'XGDMatrixSetFloatInfo', h_train_ptr, 'label', t_train_ptr, rows);

%% 创建booster
h_booster_ptr = libpointer;
h_booster_ptr_ptr = libpointer('voidPtrPtr', h_booster_ptr);
calllib('xgboost', 'XGBoosterCreate', h_train_ptr_ptr, uint64(1), h_booster_ptr_ptr);

% 设置参数
for i = 1 : length(param_fields)
    calllib('xgboost', 'XGBoosterSetParam', h_booster_ptr, param_fields{i}, params.(param_fields{i}));
end

%% 训练模型
for iter = 0 : iters_optimal
    calllib('xgboost', 'XGBoosterUpdateOneIter', h_booster_ptr, int32(iter), h_train_ptr);
end

%% 保存模型
model_file = 'xgb_model.model';
calllib('xgboost', 'XGBoosterSaveModel', h_booster_ptr, model_file);
% 新增：保存为JSON格式（Python兼容）
json_model_file = 'xgb_model.json';
calllib('xgboost', 'XGBoosterSaveModel', h_booster_ptr, json_model_file);

%% 输出模型结构
% model.iters_optimal  = iters_optimal;
% model.h_booster_ptr  = h_booster_ptr;
% model.params         = params;
% model.missing        = missing;
% model.model_file     = model_file;
model=h_booster_ptr;

