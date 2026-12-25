local LrApplication = import "LrApplication"
local LrFileUtils = import "LrFileUtils"
local LrPathUtils = import "LrPathUtils"
local LrTasks = import "LrTasks"
local Render = require "Render"

local Import = {}

local function readRequest(path, requestId)
    local file = assert(io.open(path, "rb"))
    local data = file:read(131073)
    file:close()
    assert(data and #data <= 131072, "Invalid import request size")
    local fields = {}
    local start = 1
    for field = 1, 7 do
        local boundary = assert(data:find("\0", start, true), "Invalid import request")
        fields[field] = data:sub(start, boundary - 1)
        start = boundary + 1
    end
    local finalPath = data:sub(start)
    local index = tonumber(fields[6])
    local revision = tonumber(fields[7])
    assert(fields[1] == "1" and fields[2] == requestId, "Invalid import request identity")
    assert(index and index >= 0 and fields[6]:match("^%d+$"), "Invalid selection index")
    assert(revision and revision >= 1 and fields[7]:match("^%d+$"), "Invalid revision")
    assert(finalPath ~= "" and not finalPath:find("\0", 1, true), "Invalid file path")
    return {
        request_id = requestId,
        session_id = fields[3],
        catalog_id = fields[4],
        photo_id = fields[5],
        index = index,
        revision = revision,
        final_path = finalPath,
    }
end

local function addOrFind(catalog, path, sourcePhoto)
    local function enterWrite(stackWith)
        catalog:withWriteAccessDo("Import Light Work image", function()
            assert(LrApplication.activeCatalog():getPath() == catalog:getPath(), "The active Lightroom catalog changed")
            if not catalog:findPhotoByPath(path) then
                if stackWith then
                    local found, stackTop = LrTasks.pcall(function()
                        return stackWith:getRawMetadata("topOfStackInFolderContainingPhoto")
                    end)
                    local anchor = (found and stackTop) or stackWith
                    assert(catalog:addPhoto(path, anchor, "above"), "Stacked image import failed")
                else
                    assert(catalog:addPhoto(path), "Lightroom could not import the image")
                end
            end
        end, {timeout = 3})
        assert(catalog:findPhotoByPath(path), "The image is not in the Lightroom catalog")
    end

    if catalog:findPhotoByPath(path) then return end
    if sourcePhoto then
        local stacked = LrTasks.pcall(enterWrite, sourcePhoto)
        if stacked then return end
    end
    enterWrite(nil)
end

local function perform(request, sessionId, jobs, photos)
    local catalog = LrApplication.activeCatalog()
    assert(catalog and catalog:getPath() == request.catalog_id, "Activate the original Lightroom catalog to retry import")
    local job = jobs[request.index + 1]
    assert(job and request.session_id == sessionId and job.session_id == sessionId
        and job.catalog_id == request.catalog_id and job.photo_id == request.photo_id,
        "Import request does not match the Lightroom session")

    local path = request.final_path
    local parent = LrPathUtils.parent(job.source)
    local leaf = LrPathUtils.leafName(path)
    local base = LrPathUtils.removeExtension(LrPathUtils.leafName(job.source)) .. "-Edit"
    local suffix = leaf:sub(#base + 1)
    local extension = suffix:match("(%.[a-z]+)$")
    local allowed = extension == ".tif" or extension == ".jpg" or extension == ".png" or extension == ".heic"
    local sequence = extension and suffix:sub(1, #suffix - #extension) or ""
    assert(path == LrPathUtils.child(parent, leaf) and leaf:sub(1, #base) == base
        and allowed and (sequence == "" or (sequence:match("^%-[1-9]%d*$") and sequence ~= "-1")),
        "Invalid delivery path")
    assert(LrFileUtils.exists(path) == "file", "The published file is unavailable")

    local source = photos[request.index + 1]
    if source then
        local found, sourcePath = LrTasks.pcall(function() return source:getRawMetadata("path") end)
        if not found or sourcePath ~= job.source then source = nil end
    end
    addOrFind(catalog, path, source)
end

function Import.poll(root, sessionId, jobs, photos, token)
    local requests = LrPathUtils.child(root, "import_requests")
    local receipts = LrPathUtils.child(root, "import_receipts")
    for path in LrFileUtils.files(requests) do
        local requestId = LrPathUtils.leafName(path):match("^([a-f0-9]+)%.request$")
        if requestId and #requestId == 32 and (not token
            or LrFileUtils.exists(LrPathUtils.child(requests, requestId .. "." .. token)) == "file") then
            local receiptPath = LrPathUtils.child(receipts, requestId .. ".json")
            if not LrFileUtils.exists(receiptPath) then
                local valid, request = LrTasks.pcall(readRequest, path, requestId)
                if valid then
                    local ok, message = LrTasks.pcall(perform, request, sessionId, jobs, photos)
                    request.ok = ok
                    if not ok then
                        request.error = Render.errorText(message)
                    end
                    LrTasks.pcall(Render.publish, receiptPath, request)
                end
            end
        end
    end
end

function Import.run(root, sessionId, jobs, photos, running, token)
    while running() do
        LrTasks.pcall(Import.poll, root, sessionId, jobs, photos, token)
        LrTasks.sleep(0.25)
    end
end

return Import
