' Render DOCX files to PDF with real Microsoft Word via COM (P06 A46).
' Usage: cscript //Nologo word_com_render.vbs manifest.tsv
' manifest lines: docx_path <TAB> pdf_path
Option Explicit
On Error Resume Next

Dim fso, args, ts, line, parts, word, doc, t0, dt
Set fso = CreateObject("Scripting.FileSystemObject")
Set args = WScript.Arguments
If args.Count < 1 Then
    WScript.Echo "ERR" & vbTab & "usage"
    WScript.Quit 2
End If
If Not fso.FileExists(args(0)) Then
    WScript.Echo "ERR" & vbTab & "manifest not found"
    WScript.Quit 2
End If

Set word = CreateObject("Word.Application")
If Err.Number <> 0 Then
    WScript.Echo "ERR" & vbTab & "create Word.Application " & Err.Number & " " & Err.Description
    WScript.Quit 1
End If
Err.Clear
word.Visible = False
word.DisplayAlerts = 0
word.AutomationSecurity = 3

Set ts = fso.OpenTextFile(args(0), 1)
Do Until ts.AtEndOfStream
    line = Replace(Trim(ts.ReadLine), vbCr, "")
    If Len(line) > 0 Then
        parts = Split(line, vbTab)
        If UBound(parts) >= 1 Then
            t0 = Timer
            Err.Clear
            Set doc = word.Documents.Open(parts(0), False, True, False)
            If Err.Number <> 0 Then
                WScript.Echo "ERR" & vbTab & parts(0) & vbTab & Err.Number & " " & Err.Description
            Else
                Err.Clear
                doc.ExportAsFixedFormat parts(1), 17, False, 0, 0
                If Err.Number <> 0 Then
                    WScript.Echo "ERR" & vbTab & parts(0) & vbTab & "export " & Err.Number & " " & Err.Description
                Else
                    dt = Timer - t0
                    If dt < 0 Then dt = dt + 86400
                    WScript.Echo "OK" & vbTab & parts(0) & vbTab & parts(1) & vbTab & CStr(doc.ComputeStatistics(2)) & vbTab & CStr(Round(dt, 2))
                End If
            End If
            Err.Clear
            doc.Close 0
            Err.Clear
        End If
    End If
Loop
ts.Close
word.Quit 0
Err.Clear
WScript.Echo "DONE"
