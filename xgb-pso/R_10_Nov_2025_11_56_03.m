clc;clear;close all;	
load('R_10_Nov_2025_11_56_03.mat')	
random_seed=G_out_data.random_seed ;  %界面设置的种子数 	
rng(random_seed)   	
	
data_str=G_out_data.data_path_str ;  %读取数据的路径 	
dataO=readtable(data_str,'VariableNamingRule','preserve'); %读取数据 	
data1=dataO(:,2:end);test_data=table2cell(dataO(1,2:end));	
for i=1:length(test_data)	
      if ischar(test_data{1,i})==1	
          index_la(i)=1;     %char类型	
      elseif isnumeric(test_data{1,i})==1	
          index_la(i)=2;     %double类型	
      else	
        index_la(i)=0;     %其他类型	
     end 	
end	
index_char=find(index_la==1);index_double=find(index_la==2);	
 %% 数值类型数据处理	
if length(index_double)>=1	
    data_numshuju=table2array(data1(:,index_double));	
    index_double1=index_double;	
	
    index_double1_index=1:size(data_numshuju,2);	
    data_NAN=(isnan(data_numshuju));    %找列的缺失值	
    num_NAN_ROW=sum(data_NAN);	
    index_NAN=num_NAN_ROW>round(0.2*size(data1,1));	
    index_double1(index_NAN==1)=[]; index_double1_index(index_NAN==1)=[];	
    data_numshuju1=data_numshuju(:,index_double1_index);	
    data_NAN1=(isnan(data_numshuju1));  %找行的缺失值	
    num_NAN__COL=sum(data_NAN1');	
    index_NAN1=num_NAN__COL>0;	
    index_double2_index=1:size(data_numshuju,1);	
    index_double2_index(index_NAN1==1)=[];	
    data_numshuju2=data_numshuju1(index_double2_index,:);	
    index_need_last=index_double1;	
 else	
    index_need_last=[];	
    data_numshuju2=[];	
end	
%% 文本类型数据处理	
	
data_shuju=[];	
 if length(index_char)>=1	
  for j=1:length(index_char)	
    data_get=table2array(data1(index_double2_index,index_char(j)));	
    data_label=unique(data_get);	
    if j==length(index_char)	
       data_label_str=data_label ;	
    end    	
	
     for NN=1:length(data_label)	
            idx = find(ismember(data_get,data_label{NN,1}));  	
            data_shuju(idx,j)=NN; 	
     end	
  end	
 end	
label_all_last=[index_char,index_need_last];	
[~,label_max]=max(label_all_last);	
 if(label_max==length(label_all_last))	
     str_label=0; %标记输出是否字符类型	
     data_all_last=[data_shuju,data_numshuju2];	
     label_all_last=[index_char,index_need_last];	
 else	
    str_label=1;	
    data_all_last=[data_numshuju2,data_shuju];	
    label_all_last=[index_need_last,index_char];     	
 end	
 data=data_all_last;	
 data_biao_all=data1.Properties.VariableNames;	
 for j=1:length(label_all_last)	
    data_biao{1,j}=data_biao_all{1,label_all_last(j)};	
 end	
	
% 异常值检测	
	
 unique_index_ab=G_out_data.unique_index_ab; 	
 data(:,unique_index_ab)=[];	
 label_all_last(unique_index_ab)=[];	
 data_biao1=data_biao; data_biao1(unique_index_ab)=[]; 	
	
data=data;	
	
%%  特征处理 特征选择或者降维	
	
 A_data1=data;	
 data_biao1=data_biao;	
 select_feature_num=G_out_data.select_feature_num1;   %特征选择的个数	
	
print_index_name=[]; 	
[xiangguan,Pxiangguan]=corr(A_data1,'Type','Pearson'); %Pearson 相关性分析 	
type=random_seed; index_name=data_biao1;	
y_index = index_name; x_index=index_name;  	
	
color_get=reli_plot(xiangguan,Pxiangguan,x_index,y_index,type); 	
feature_need=abs(xiangguan); feature_need(isnan(feature_need))=0; index_negative=find(xiangguan(end,1:end-1)<0);	
[~,sort_feature]=sort(feature_need(end,1:end-1),'descend'); 	
for NN=1:select_feature_num 	
     print_index_name{1,NN}=index_name{1,sort_feature(NN)}; 	
end 	
disp('选择特征');disp(print_index_name) 	
feature_need_last=sort_feature(1:select_feature_num);    %选择特征的位置 	
data_select=[A_data1(:,feature_need_last),A_data1(:,end)];  %经过特征选择后的数据 	
color_get= G_out_data.color_get;  %热图	
	
	
	
	
%% 数据划分	
x_feature_label=data_select(:,1:end-1);    %x特征	
y_feature_label=data_select(:,end);          %y标签	
index_label1=1:(size(x_feature_label,1));	
index_label=G_out_data.spilt_label_data;  % 数据索引	
if isempty(index_label)	
     index_label=index_label1;	
end	
spilt_ri=G_out_data.spilt_rio;  %划分比例 训练集:验证集:测试集	
train_num=round(spilt_ri(1)/(sum(spilt_ri))*size(x_feature_label,1));          %训练集个数	
vaild_num=round((spilt_ri(1)+spilt_ri(2))/(sum(spilt_ri))*size(x_feature_label,1)); %验证集个数	
 %训练集，验证集，测试集	
train_x_feature_label=x_feature_label(index_label(1:train_num),:);	
train_y_feature_label=y_feature_label(index_label(1:train_num),:);	
vaild_x_feature_label=x_feature_label(index_label(train_num+1:vaild_num),:);	
vaild_y_feature_label=y_feature_label(index_label(train_num+1:vaild_num),:);	
test_x_feature_label=x_feature_label(index_label(vaild_num+1:end),:);	
test_y_feature_label=y_feature_label(index_label(vaild_num+1:end),:);	
%Zscore 标准化	
%训练集	
x_mu = mean(train_x_feature_label);  x_sig = std(train_x_feature_label); 	
train_x_feature_label_norm = (train_x_feature_label - x_mu) ./ x_sig;    % 训练数据标准化	
y_mu = mean(train_y_feature_label);  y_sig = std(train_y_feature_label); 	
train_y_feature_label_norm = (train_y_feature_label - y_mu) ./ y_sig;    % 训练数据标准化  	
%验证集	
vaild_x_feature_label_norm = (vaild_x_feature_label - x_mu) ./ x_sig;    %验证数据标准化	
vaild_y_feature_label_norm=(vaild_y_feature_label - y_mu) ./ y_sig;  %验证数据标准化	
%测试集	
test_x_feature_label_norm = (test_x_feature_label - x_mu) ./ x_sig;    % 测试数据标准化	
test_y_feature_label_norm = (test_y_feature_label - y_mu) ./ y_sig;    % 测试数据标准化  	
	
%% 参数设置	
num_pop=G_out_data.num_pop1;   %种群数量	
num_iter=G_out_data.num_iter1;   %种群迭代数	
method_mti=G_out_data.method_mti1;   %优化方法	
BO_iter=G_out_data.BO_iter;   %贝叶斯迭代次数	
min_batchsize=G_out_data.min_batchsize;   %batchsize	
max_epoch=G_out_data.max_epoch1;   %maxepoch	
hidden_size=G_out_data.hidden_size1;   %hidden_size	
attention_label=G_out_data.attention_label;   %注意力机制标签	
attention_head=G_out_data.attention_head;   %注意力机制设置	
	
	
	
%% 算法处理块	
	
	
	
	
disp('XGBoost回归')	
t1=clock; 	
paramters.maxiter=500;        	
paramters.train_booster='gbtree';	
paramters.objective='reg:linear';	
paramters.depth_max=5;       	
paramters.learn_rate=0.1;   	
paramters.min_child=1;      	
paramters.subsample=0.95;  	
paramters.colsample_bytree=1;	
paramters.num_parallel_tree=1; 	
	
	
[Mdl,fitness,~,pop_XGB] = optimize_fitrtrXGB(train_x_feature_label_norm,train_y_feature_label_norm,vaild_x_feature_label_norm,vaild_y_feature_label_norm,num_pop,num_iter,method_mti);   	
y_train_predict_norm=predict_xgb(Mdl,train_x_feature_label_norm);  %训练集预测结果	
y_vaild_predict_norm=predict_xgb(Mdl,vaild_x_feature_label_norm);  %验证集预测结果	
y_test_predict_norm=predict_xgb(Mdl,test_x_feature_label_norm);  %测试集预测结果	
t2=clock;	
 Time=t2(3)*3600*24+t2(4)*3600+t2(5)*60+t2(6)-(t1(3)*3600*24+t1(4)*3600+t1(5)*60+t1(6));       	
	
	
	
 y_train_predict=y_train_predict_norm*y_sig+y_mu;  %反标准化操作 	
 y_vaild_predict=y_vaild_predict_norm*y_sig+y_mu; 	
 y_test_predict=y_test_predict_norm*y_sig+y_mu; 	
 train_y=train_y_feature_label; disp('***************************************************************************************************************')   	
 train_MAE=sum(abs(y_train_predict-train_y))/length(train_y) ; disp(['训练集平均绝对误差MAE：',num2str(train_MAE)])	
 train_MAPE=sum(abs((y_train_predict-train_y)./train_y))/length(train_y); disp(['训练集平均相对误差MAPE：',num2str(train_MAPE)])	
 train_MSE=(sum(((y_train_predict-train_y)).^2)/length(train_y)); disp(['训练集均方误差MSE：',num2str(train_MSE)]) 	
 train_RMSE=sqrt(sum(((y_train_predict-train_y)).^2)/length(train_y)); disp(['训练集均方根误差RMSE：',num2str(train_RMSE)]) 	
 train_R2= 1 - (norm(train_y - y_train_predict)^2 / norm(train_y - mean(train_y))^2);   disp(['训练集R方系数R2：',num2str(train_R2)]) 	
 vaild_y=vaild_y_feature_label;disp('***************************************************************************************************************')	
 vaild_MAE=sum(abs(y_vaild_predict-vaild_y))/length(vaild_y) ; disp(['验证集平均绝对误差MAE：',num2str(vaild_MAE)])	
 vaild_MAPE=sum(abs((y_vaild_predict-vaild_y)./vaild_y))/length(vaild_y); disp(['验证集平均相对误差MAPE：',num2str(vaild_MAPE)])	
 vaild_MSE=(sum(((y_vaild_predict-vaild_y)).^2)/length(vaild_y)); disp(['验证集均方误差MSE：',num2str(vaild_MSE)])     	
 vaild_RMSE=sqrt(sum(((y_vaild_predict-vaild_y)).^2)/length(vaild_y)); disp(['验证集均方根误差RMSE：',num2str(vaild_RMSE)]) 	
 vaild_R2= 1 - (norm(vaild_y - y_vaild_predict)^2 / norm(vaild_y - mean(vaild_y))^2);    disp(['验证集R方系数R2:  ',num2str(vaild_R2)])			
 test_y=test_y_feature_label;disp('***************************************************************************************************************');   	
 test_MAE=sum(abs(y_test_predict-test_y))/length(test_y) ; disp(['测试集平均绝对误差MAE：',num2str(test_MAE)])        	
 test_MAPE=sum(abs((y_test_predict-test_y)./test_y))/length(test_y); disp(['测试集平均相对误差MAPE：',num2str(test_MAPE)])	
 test_MSE=(sum(((y_test_predict-test_y)).^2)/length(test_y)); disp(['测试集均方误差MSE：',num2str(test_MSE)]) 	
 test_RMSE=sqrt(sum(((y_test_predict-test_y)).^2)/length(test_y)); disp(['测试集均方根误差RMSE：',num2str(test_RMSE)]) 	
 test_R2= 1 - (norm(test_y - y_test_predict)^2 / norm(test_y - mean(test_y))^2);   disp(['测试集R方系数R2：',num2str(test_R2)]) 	
	
	
 test_y1=[vaild_y_feature_label;test_y_feature_label];  y_test_predict1=[y_vaild_predict;y_test_predict];;disp('验证集+测试集***************************************************************************************************************');   	
 test1_MAE=sum(abs(y_test_predict1-test_y1))/length(test_y1) ; disp(['验证集+测试集平均绝对误差MAE：',num2str(test1_MAE)])        	
 test1_MAPE=sum(abs((y_test_predict1-test_y1)./test_y1))/length(test_y1); disp(['验证集+测试集平均相对误差MAPE：',num2str(test1_MAPE)])	
 test1_MSE=(sum(((y_test_predict1-test_y1)).^2)/length(test_y1)); disp(['验证集+测试集均方误差MSE：',num2str(test1_MSE)]) 	
 test1_RMSE=sqrt(sum(((y_test_predict1-test_y1)).^2)/length(test_y1)); disp(['验证集+测试集均方根误差RMSE：',num2str(test1_RMSE)]) 	
 test1_R2= 1 -sum((test_y1 - y_test_predict1).^2) /sum((test_y1 - mean(test_y1)).^2);   disp(['验证集+测试集R方系数R2：',num2str(test1_R2)])	
 disp(['算法运行时间Time: ',num2str(Time)])	
	
	
	
	
	
	
	
	
	
	
	
	
	
	
	
	
	
	
	
%% 绘图块	
color_list=G_out_data.color_list;   %颜色数据库	
rand_list1=G_out_data.rand_list1;   %颜色数据库	
Line_Width=G_out_data.Line_Width;   %线粗细	
makesize=G_out_data.makesize;   %标记大小	
yang_str2=G_out_data.yang_str2;   %符号库	
yang_str3=G_out_data.yang_str3;   %符号库	
kuang_width=G_out_data.kuang_width;   %画图展示数据	
show_num=G_out_data.show_num;   %测试集画图展示数据	
show_num1=G_out_data.show_num1;   %验证集画图展示数据	
show_num2=G_out_data.show_num2;   %训练集画图展示数据	
	
FontSize=G_out_data.FontSize;   %字体设置	
xlabel1=G_out_data.xlabel1;   %	
ylabel1=G_out_data.ylabel1;   %	
title1=G_out_data.title1;   %	
legend1=G_out_data.legend1;   %图例	
box1=G_out_data.box1;   %框	
le_kuang=G_out_data.le_kuang;   %图例框	
grid1=G_out_data.grid1;   %网格	
yang_fu3_ku=G_out_data.yang_fu3_ku;  %总体符号库	
color_index=G_out_data.color_index;	
yangsi_idnex=G_out_data.yangsi_idnex;  %总体样式库 	
  	
  	
	
XX=1:length(train_y_feature_label);	
index_show=1:show_num2;	
	
figure_density(yangsi_idnex(5),y_train_predict,train_y_feature_label,'训练集') 	
figure('Position',[200,200,600,350]); 	
plot(gca,XX(index_show),train_y_feature_label(index_show),yang_fu3_ku{1,yangsi_idnex(1)},'Color',color_list(yangsi_idnex(3),:),'LineWidth',Line_Width(1)) 	
hold (gca,'on') 	
%拟合值 	
plot(gca, XX(index_show),y_train_predict(index_show),yang_fu3_ku{1,yangsi_idnex(2)},'Color',color_list(yangsi_idnex(4),:),'LineWidth',Line_Width(1),'MarkerSize',makesize) 	
hold (gca,'on') 	
	
	
set(gca,'FontSize',FontSize,'LineWidth',kuang_width)	
xlabel(gca,xlabel1)	
ylabel(gca,ylabel1)	
title(gca,'训练集结果')	
legend(gca,legend1) 	
box(gca,box1)	
legend(gca,le_kuang) %图例框消失	
grid(gca,grid1)	
	
	
	
	
	
XX=1:length(vaild_y_feature_label);	
 index_show=1:show_num1;	
	
	
figure_density(yangsi_idnex(5),y_vaild_predict,vaild_y_feature_label,'验证集') 	
figure('Position',[200,200,600,350]); 	
plot(gca,XX(index_show),vaild_y_feature_label(index_show),yang_fu3_ku{1,yangsi_idnex(1)},'Color',color_list(yangsi_idnex(3),:),'LineWidth',Line_Width(1)) 	
hold (gca,'on') 	
%拟合值 	
plot(gca, XX(index_show),y_vaild_predict(index_show),yang_fu3_ku{1,yangsi_idnex(2)},'Color',color_list(yangsi_idnex(4),:),'LineWidth',Line_Width(1),'MarkerSize',makesize) 	
hold (gca,'on') 	
	
	
set(gca,'FontSize',FontSize,'LineWidth',kuang_width)	
xlabel(gca,xlabel1)	
ylabel(gca,ylabel1)	
title(gca,'验证集结果')	
legend(gca,legend1) 	
box(gca,box1)	
legend(gca,le_kuang) %图例框消失	
grid(gca,grid1)	
	
	
XX=1:length(test_y_feature_label);	
index_show=1:show_num;	
figure_density(yangsi_idnex(5),y_test_predict,test_y_feature_label,'测试集') 	
figure('Position',[200,200,600,350]); 	
plot(gca,XX(index_show),test_y_feature_label(index_show),yang_fu3_ku{1,yangsi_idnex(1)},'Color',color_list(yangsi_idnex(3),:),'LineWidth',Line_Width(1)) 	
hold (gca,'on') 	
%拟合值 	
plot(gca, XX(index_show),y_test_predict(index_show),yang_fu3_ku{1,yangsi_idnex(2)},'Color',color_list(yangsi_idnex(4),:),'LineWidth',Line_Width(1),'MarkerSize',makesize) 	
hold (gca,'on') 	
	
set(gca,'FontSize',FontSize,'LineWidth',kuang_width)	
xlabel(gca,xlabel1)	
ylabel(gca,ylabel1)	
title(gca,'测试集结果')	
legend(gca,legend1) 	
box(gca,box1)	
legend(gca,le_kuang) %图例框消失	
grid(gca,grid1)	
	
figure		
fu_str4=G_out_data.fu_str4;	
rand_list4=G_out_data.rand_list4;	
	
data_get=[train_y_feature_label,y_train_predict];   	
hh(1)=scatter(data_get(:,1),data_get(:,2),makesize*10,'filled','CData',color_list(rand_list4(1),:),'LineWidth',Line_Width(1),'Marker',fu_str4{1,1}); hold on;   	
data_get1=[test_y_feature_label,y_test_predict];   	
hh(2)=scatter(data_get1(:,1),data_get1(:,2),makesize*10,'filled','CData',color_list(rand_list4(2),:),'LineWidth',Line_Width(1),'Marker',fu_str4{1,2}); hold on;   	
   	
lm1 = fitlm(train_y_feature_label, y_train_predict);    % 获取 R^2 系数 	
[y_pred1, y_ci1] = predict(lm1, train_y_feature_label);   	
R2_train = lm1.Rsquared.Ordinary; %R2系数   	
[sorted_x, sortIdx] = sort(train_y_feature_label);   	
   	
h1(1)=fill(gca,[train_y_feature_label(sortIdx)',fliplr(train_y_feature_label(sortIdx)')],[y_ci1(sortIdx,1)',fliplr(y_ci1(sortIdx,2)')],color_list(rand_list4(1),:),'EdgeColor',[1,1,1],'FaceAlpha', 0.3);hold on   	
h2(1)=plot(train_y_feature_label,y_pred1,'Color',color_list(rand_list4(1),:)); hold on   	
   	
lm2 = fitlm(test_y_feature_label, y_test_predict);   	
R2_test = lm2.Rsquared.Ordinary; %R2系数   	
[y_pred2, y_ci2] = predict(lm2, test_y_feature_label);   	
[sorted_x1, sortIdx1] = sort(test_y_feature_label);   	
h1(2)=fill(gca,[test_y_feature_label(sortIdx1)',fliplr(test_y_feature_label(sortIdx1)')],[y_ci2(sortIdx1,1)',fliplr(y_ci2(sortIdx1,2)')],color_list(rand_list4(2),:),'EdgeColor',[1,1,1],'FaceAlpha', 0.3);hold on   	
h2(2)=plot(test_y_feature_label,y_pred2,'Color',color_list(rand_list4(2),:));hold on   	
txt_set = [ newline 'Train: R^2 = ',num2str(R2_train)...   	
     newline 'Test: R^2 = ',num2str(R2_test)];   	
   	
text(min(train_y_feature_label)+0.05*(max(train_y_feature_label)-min(train_y_feature_label)),max(y_train_predict)-0.1*(max(y_train_predict)-min(y_train_predict)),txt_set,  'color','k','FontName',' Times New Roman','FontSize', 11)   	
xlabel('true');ylabel('predict')   	
set(gca,'FontName',' Times New Roman','FontSize', 12)   	
for i=1:2   	
     Phdl1(i)=PlotDensHist1( hh(i));hold on        	
     Phdl1(i).plotDensHist1();hold on      	
end   	
legend([hh,h1,h2],{'train true','test true','train 95% conf. bounds','test 95% conf. bounds','train regerss fit','test regerss fit'},'EdgeColor',[0.8,0.8,0.8],'FontSize',11,'FontName','Times New Roman','Location','southeast');   	
	
figure		
fu_str4=G_out_data.fu_str4;	
rand_list4=G_out_data.rand_list4;	
	
data_get=[train_y_feature_label,y_train_predict];   	
hh(1)=scatter(data_get(:,1),data_get(:,2),makesize*10,'filled','CData',color_list(rand_list4(1),:),'LineWidth',Line_Width(1),'Marker',fu_str4{1,1}); hold on;   	
data_get1=[test_y_feature_label,y_test_predict];   	
hh(2)=scatter(data_get1(:,1),data_get1(:,2),makesize*10,'filled','CData',color_list(rand_list4(2),:),'LineWidth',Line_Width(1),'Marker',fu_str4{1,2}); hold on;   	
   	
lm1 = fitlm(train_y_feature_label, y_train_predict);    % 获取 R^2 系数 	
[y_pred1, y_ci1] = predict(lm1, train_y_feature_label);   	
R2_train = lm1.Rsquared.Ordinary; %R2系数   	
[sorted_x, sortIdx] = sort(train_y_feature_label);   	
   	
h1(1)=fill(gca,[train_y_feature_label(sortIdx)',fliplr(train_y_feature_label(sortIdx)')],[y_ci1(sortIdx,1)',fliplr(y_ci1(sortIdx,2)')],color_list(rand_list4(1),:),'EdgeColor',[1,1,1],'FaceAlpha', 0.3);hold on   	
h2(1)=plot(train_y_feature_label,y_pred1,'Color',color_list(rand_list4(1),:)); hold on   	
   	
lm2 = fitlm(test_y_feature_label, y_test_predict);   	
R2_test = lm2.Rsquared.Ordinary; %R2系数   	
[y_pred2, y_ci2] = predict(lm2, test_y_feature_label);   	
[sorted_x1, sortIdx1] = sort(test_y_feature_label);   	
h1(2)=fill(gca,[test_y_feature_label(sortIdx1)',fliplr(test_y_feature_label(sortIdx1)')],[y_ci2(sortIdx1,1)',fliplr(y_ci2(sortIdx1,2)')],color_list(rand_list4(2),:),'EdgeColor',[1,1,1],'FaceAlpha', 0.3);hold on   	
h2(2)=plot(test_y_feature_label,y_pred2,'Color',color_list(rand_list4(2),:));hold on   	
txt_set = [ newline 'Train: R^2 = ',num2str(R2_train)...   	
     newline 'Test: R^2 = ',num2str(R2_test)];   	
set(gca,'FontSize',FontSize,'LineWidth',kuang_width)   	
text(min(train_y_feature_label)+0.05*(max(train_y_feature_label)-min(train_y_feature_label)),max(y_train_predict)-0.1*(max(y_train_predict)-min(y_train_predict)),txt_set,  'color','k','FontName',' Times New Roman','FontSize', 11)   	
xlabel('true');ylabel('predict')   	
set(gca,'FontName',' Times New Roman','FontSize', 12)   	
legend([hh,h1,h2],{'train true','test true','train 95% conf. bounds','test 95% conf. bounds','train regerss fit','test regerss fit'},'EdgeColor',[0.8,0.8,0.8],'FontSize',11,'FontName','Times New Roman','Location','southeast');   	
