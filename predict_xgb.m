function Ypre =predict_xgb(model,p_test)
if ~libisloaded('xgboost')
    loadlibrary('xgboost');
end

% *********************************************************************************
%%  读取模型
h_booster_ptr = model;

%%  得到输入数据相关属性
rows = uint64(size(p_test, 1));
cols = uint64(size(p_test, 2));
p_test = p_test'; 
missing = single(NaN);   
%%  设置必要的指针
h_test_ptr = libpointer;
h_test_ptr_ptr = libpointer('voidPtrPtr', h_test_ptr);
test_ptr = libpointer('singlePtr', single(p_test));
calllib('xgboost', 'XGDMatrixCreateFromMat', test_ptr, rows, cols, missing, h_test_ptr_ptr);

%%  仿真预测
out_len_ptr = libpointer('uint64Ptr', uint64(0));
f = libpointer('singlePtr');
f_ptr = libpointer('singlePtrPtr', f);
calllib('xgboost', 'XGBoosterPredict', h_booster_ptr, h_test_ptr, int32(0), uint32(0), int32(0), out_len_ptr, f_ptr);

%%  提取预测
n_outputs = out_len_ptr.Value;
setdatatype(f, 'singlePtr', n_outputs);

%%  得到最终输出
Ypre = double(f.Value);


%******************************************************************************************
%% 读取模型
% booster_ptr = libpointer('voidPtrPtr');
% calllib('xgboost', 'XGBoosterCreate', libpointer('voidPtrPtr', []), uint64(0), booster_ptr);
% 
% % 检查模型文件是否存在
% if ~isfield(model, 'model_file') || ~isfile(model.model_file)
%     error('模型文件未找到，请确保训练时已正确保存模型。');
% end
% 
% % 加载模型
% calllib('xgboost', 'XGBoosterLoadModel', booster_ptr.Value, model.model_file);
% 
% % 再次设置参数（保险起见）
% param_fields = fields(model.params);
% for i = 1 : length(param_fields)
%     calllib('xgboost', 'XGBoosterSetParam', booster_ptr.Value, param_fields{i}, model.params.(param_fields{i}));
% end
% 
% %% 构建测试数据 DMatrix
% rows = uint64(size(p_test, 1));
% cols = uint64(size(p_test, 2));
% p_test = p_test';
% 
% h_test_ptr = libpointer;
% h_test_ptr_ptr = libpointer('voidPtrPtr', h_test_ptr);
% test_ptr = libpointer('singlePtr', single(p_test));
% calllib('xgboost', 'XGDMatrixCreateFromMat', test_ptr, rows, cols, model.missing, h_test_ptr_ptr);
% 
% %% 预测
% out_len_ptr = libpointer('uint64Ptr', uint64(0));
% f = libpointer('singlePtr');
% f_ptr = libpointer('singlePtrPtr', f);
% calllib('xgboost', 'XGBoosterPredict', booster_ptr.Value, h_test_ptr, int32(0), uint32(0), int32(0), out_len_ptr, f_ptr);
% 
% n_outputs = out_len_ptr.Value;
% setdatatype(f, 'singlePtr', n_outputs);
% Ypre = double(f.Value);