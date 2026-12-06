import pandas as pd
import pytest
from dataclasses import replace
from batch_service import read_table,classify_table,export_table,BatchError

def test_rows_and_columns_preserved(fake_service):
    frame=pd.DataFrame({"id":[3,1,2],"text":["مرحبا","", "شكرا"]})
    result=classify_table(frame,"text",fake_service)
    assert result.id.tolist()==[3,1,2]
    assert result.text.tolist()==frame.text.tolist()
    assert result.model_prediction.tolist()==["OFF",None,"OFF"]
    assert result.processing_error.iloc[1]

def test_missing_column(fake_service):
    with pytest.raises(BatchError):classify_table(pd.DataFrame({"text":["x"]}),"missing",fake_service)

def test_file_validation(tmp_path,fake_service):
    path=tmp_path/"file.txt";path.write_text("text\nx")
    with pytest.raises(BatchError):read_table(path,fake_service.settings)

def test_csv_and_xlsx(tmp_path,fake_service):
    original=pd.DataFrame({"text":["مرحبا","شكرا"],"id":["001","002"]})
    for ext in ["csv","xlsx"]:
        path=tmp_path/("input."+ext)
        if ext=="csv":original.to_csv(path,index=False)
        else:original.to_excel(path,index=False)
        assert read_table(path,fake_service.settings).id.tolist()==["001","002"]

def test_collision(fake_service):
    with pytest.raises(BatchError):classify_table(pd.DataFrame({"text":["x"],"model_prediction":["old"]}),"text",fake_service)

def test_export_formula_safe(tmp_path):
    frame=pd.DataFrame({"text":["=1+1","مرحبا"]})
    exported=export_table(frame,tmp_path)
    assert pd.read_csv(exported).text.iloc[0]=="'=1+1"
    assert frame.text.iloc[0]=="=1+1"

def test_row_limit(tmp_path,fake_service):
    path=tmp_path/"too_many.csv";pd.DataFrame({"text":["x"]*3}).to_csv(path,index=False)
    with pytest.raises(BatchError):read_table(path,replace(fake_service.settings,max_rows=2))

def test_maximum_1000_row_batch_is_complete_and_ordered(fake_service):
    fake_service.settings = replace(fake_service.settings, max_rows=1000, batch_size=16)
    frame = pd.DataFrame({
        "id": list(range(1000)),
        "text": [f"نص {index}" for index in range(1000)],
    })
    result = classify_table(frame, "text", fake_service)
    assert len(result) == 1000
    assert result.id.tolist() == list(range(1000))
    assert result.model_prediction.eq("OFF").all()
    assert result.processing_error.fillna("").eq("").all()
