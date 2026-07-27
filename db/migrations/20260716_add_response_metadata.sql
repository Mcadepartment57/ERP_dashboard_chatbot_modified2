IF COL_LENGTH('dbo.tblMessages', 'ResponseMetadata') IS NULL
BEGIN
    ALTER TABLE dbo.tblMessages
        ADD ResponseMetadata NVARCHAR(MAX) NULL;
END;
